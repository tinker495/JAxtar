import math
from dataclasses import fields
from functools import partial
from typing import Any, Callable

import chex
import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import Xtructurable

from neural_util.basemodel import DistanceModel
from train_util.sampling import (
    compute_diffusion_targets,
    deduplicate_key_tree,
    make_diffusion_step_selector,
    prepare_shuffled_path_sampling,
    wrap_dataset_runner,
)
from train_util.trajectory_dataset_adapter import (
    create_hindsight_target_shuffled_path,
    create_hindsight_target_triangular_shuffled_path,
    create_target_shuffled_path,
)
from train_util.util import (
    BackupOperator,
    derive_backup_noise_key,
    masked_backup_shift_ms,
    noisy_argmin_backup,
    sparsemax_min_backup,
)


def _state_key(
    puzzle: Puzzle, solve_configs: Xtructurable, states: Xtructurable
) -> tuple[Xtructurable, ...]:
    # A fixed goal can still have instance-specific transition rules.
    if puzzle.fixed_target and not fields(puzzle.InstanceContext):
        return (states,)
    return solve_configs, states


def _infer_neighbor_heuristics(
    puzzle: Puzzle,
    model: DistanceModel,
    preproc_fn: Callable,
    solve_configs: Xtructurable,
    neighbors: Xtructurable,
    infer: Callable,
    key: chex.PRNGKey,
) -> jax.Array:
    if not model.supports_row_independent_inference:
        preproc_neighbors = jax.vmap(jax.vmap(preproc_fn, in_axes=(0, 0)), in_axes=(None, 0))(
            solve_configs, neighbors
        )
        return jax.lax.map(
            lambda pair: infer(*pair),
            (jax.random.split(key, preproc_neighbors.shape[0]), preproc_neighbors),
        )

    actions, rows = neighbors.shape[:2]
    total = actions * rows
    flat_neighbors = neighbors.reshape((-1,))
    broadcast_sc = jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (actions, *leaf.shape)).reshape(
            (total, *leaf.shape[1:])
        ),
        solve_configs,
    )
    _, indices, inverse, count = deduplicate_key_tree(
        _state_key(puzzle, broadcast_sc, flat_neighbors)
    )

    def eval_chunk(sel_sc: Xtructurable, sel_nb: Xtructurable) -> jax.Array:
        return infer(key, jax.vmap(preproc_fn)(sel_sc, sel_nb))

    prediction_spec = jax.eval_shape(eval_chunk, solve_configs, neighbors[0])

    def condition(carry):
        index, _ = carry
        return index * rows < count

    def body(carry):
        index, result = carry
        selected = jax.lax.dynamic_slice(indices, (index * rows,), (rows,))
        safe_selected = jnp.clip(selected, 0, total - 1)
        prediction = eval_chunk(solve_configs[safe_selected % rows], flat_neighbors[safe_selected])
        result = jax.lax.dynamic_update_slice(result, prediction.reshape((rows,)), (index * rows,))
        return index + 1, result

    _, result = jax.lax.while_loop(
        condition, body, (jnp.int32(0), jnp.zeros((total,), dtype=prediction_spec.dtype))
    )
    return result[inverse].reshape((actions, *prediction_spec.shape))


def _reduce_td_candidates(
    heur: jax.Array,
    cost: jax.Array,
    neighbors_solved: jax.Array,
    backup_noise_std: jax.Array | None,
    noise_key: chex.PRNGKey,
    backup_operator: BackupOperator = "noisy_argmin",
) -> tuple[jax.Array, jax.Array]:
    heur = jnp.where(neighbors_solved, jnp.asarray(0.0, dtype=heur.dtype), heur)
    backup = jnp.where(jnp.isfinite(cost), heur + cost, cost)
    candidates = jnp.maximum(backup, cost)
    hard = jnp.min(candidates, axis=0)
    if backup_noise_std is None:
        return hard, hard
    if backup_operator == "sparsemax":
        smoothed = sparsemax_min_backup(
            candidates,
            candidates,
            temperature=backup_noise_std,
            axis=0,
        )
    else:
        smoothed = noisy_argmin_backup(
            candidates,
            candidates,
            noise_std=backup_noise_std,
            key=noise_key,
            axis=0,
        )
    has_solved_neighbor = jnp.any(neighbors_solved & jnp.isfinite(cost), axis=0)
    return jnp.where(has_solved_neighbor, hard, smoothed), hard


def _compute_row_independent_td_targets(
    puzzle: Puzzle,
    preproc_fn: Callable,
    heuristic_model: DistanceModel,
    minibatch_size: int,
    target_heuristic_params: Any,
    solve_configs: Xtructurable,
    states: Xtructurable,
    key: chex.PRNGKey,
    backup_noise_std: jax.Array | None = None,
    backup_operator: BackupOperator = "noisy_argmin",
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    total = solve_configs.shape[0]
    is_solved = puzzle.batched_is_solved(solve_configs, states, multi_solve_config=True).reshape(
        (-1,)
    )
    unique_mask, inverse_indices = xnp.unique_mask(
        _state_key(puzzle, solve_configs, states),
        exact=True,
        return_index=False,
        return_inverse=True,
    )

    # Compact unsolved unique representatives in original trajectory order rather than
    # hash-sorted unique_indices order so adjacent trajectory states stay in the same
    # chunk and maximize within-chunk neighbor deduplication.
    active_mask = unique_mask & (~is_solved)
    active_rows, eval_count = xnp.compact(
        jnp.arange(total, dtype=jnp.int32), active_mask, fill_value=total
    )

    def compute_heur_for_action(model_key: chex.PRNGKey, preproc_neighbor: jax.Array) -> jax.Array:
        return heuristic_model.apply(
            target_heuristic_params,
            preproc_neighbor,
            training=False,
            rngs={"params": model_key},
        ).squeeze(-1)

    def probe_target_dtype(sample_sc: Xtructurable, sample_st: Xtructurable) -> jax.Array:
        neighbors, cost = puzzle.batched_get_neighbours(
            sample_sc,
            sample_st,
            filleds=jnp.ones(minibatch_size),
            multi_solve_config=True,
        )
        sample_heur = compute_heur_for_action(key, jax.vmap(preproc_fn)(sample_sc, neighbors[0]))
        return jnp.maximum(sample_heur + cost[0], cost[0])

    target_dtype = jax.eval_shape(
        probe_target_dtype, solve_configs[:minibatch_size], states[:minibatch_size]
    ).dtype

    def condition(carry):
        chunk_idx = carry[0]
        return chunk_idx * minibatch_size < eval_count

    def body(carry):
        if backup_noise_std is not None:
            chunk_idx, unique_targets, unique_hard_targets = carry
        else:
            chunk_idx, unique_targets = carry
            unique_hard_targets = None
        offset = chunk_idx * minibatch_size
        chunk_rows = jax.lax.dynamic_slice(active_rows, (offset,), (minibatch_size,))
        slot_valid = chunk_rows < total
        # Duplicate slot 0 into tail padding so neighbor deduplication collapses padded
        # slots without extra network evaluations.
        safe_rows = jnp.where(slot_valid, chunk_rows, chunk_rows[0])
        chunk_sc = solve_configs[safe_rows]
        chunk_st = states[safe_rows]
        neighbors, cost = puzzle.batched_get_neighbours(
            chunk_sc,
            chunk_st,
            filleds=jnp.ones(minibatch_size),
            multi_solve_config=True,
        )
        heur = _infer_neighbor_heuristics(
            puzzle,
            heuristic_model,
            preproc_fn,
            chunk_sc,
            neighbors,
            compute_heur_for_action,
            jax.random.fold_in(key, chunk_idx),
        )
        neighbors_solved = jax.vmap(
            lambda n: puzzle.batched_is_solved(chunk_sc, n, multi_solve_config=True)
        )(neighbors)
        # Share one backup-noise draw per deduplicated unique state per batch to keep
        # deduplication zero-overhead while still resampling freshly every iteration.
        chunk_targets, chunk_hard = _reduce_td_candidates(
            heur,
            cost,
            neighbors_solved,
            backup_noise_std,
            derive_backup_noise_key(key, chunk_idx),
            backup_operator=backup_operator,
        )
        chunk_groups = jnp.where(slot_valid, inverse_indices[safe_rows], total)
        unique_targets = unique_targets.at[chunk_groups].set(chunk_targets, mode="drop")
        if unique_hard_targets is not None:
            unique_hard_targets = unique_hard_targets.at[chunk_groups].set(chunk_hard, mode="drop")
            return chunk_idx + 1, unique_targets, unique_hard_targets
        return chunk_idx + 1, unique_targets

    zeros = jnp.zeros((total,), dtype=target_dtype)
    if backup_noise_std is not None:
        _, unique_targets, unique_hard_targets = jax.lax.while_loop(
            condition, body, (jnp.int32(0), zeros, zeros)
        )
        hard_target_heuristic = jnp.where(is_solved, 0.0, unique_hard_targets[inverse_indices])
    else:
        _, unique_targets = jax.lax.while_loop(condition, body, (jnp.int32(0), zeros))
        hard_target_heuristic = None
    target_heuristic = jnp.where(is_solved, 0.0, unique_targets[inverse_indices])
    return target_heuristic, is_solved, inverse_indices, hard_target_heuristic


def _compute_scan_td_targets(
    puzzle: Puzzle,
    preproc_fn: Callable,
    heuristic_model: DistanceModel,
    minibatch_size: int,
    target_heuristic_params: Any,
    solve_configs: Xtructurable,
    states: Xtructurable,
    key: chex.PRNGKey,
    backup_noise_std: jax.Array | None = None,
    backup_operator: BackupOperator = "noisy_argmin",
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    minibatched_solve_configs = solve_configs.reshape((-1, minibatch_size))
    minibatched_states = states.reshape((-1, minibatch_size))

    def get_minibatched_datasets(_, vals):
        chunk_sc, chunk_st, inference_key = vals
        solved = puzzle.batched_is_solved(chunk_sc, chunk_st, multi_solve_config=True)
        neighbors, cost = puzzle.batched_get_neighbours(
            chunk_sc, chunk_st, filleds=jnp.ones(minibatch_size), multi_solve_config=True
        )

        def compute_heur_for_action(model_key, preproc_neighbor):
            return heuristic_model.apply(
                target_heuristic_params,
                preproc_neighbor,
                training=False,
                rngs={"params": model_key},
            ).squeeze(-1)

        heur = _infer_neighbor_heuristics(
            puzzle,
            heuristic_model,
            preproc_fn,
            chunk_sc,
            neighbors,
            compute_heur_for_action,
            inference_key,
        )
        neighbors_solved = jax.vmap(
            lambda n: puzzle.batched_is_solved(chunk_sc, n, multi_solve_config=True)
        )(neighbors)
        target_heuristic, hard_heuristic = _reduce_td_candidates(
            heur,
            cost,
            neighbors_solved,
            backup_noise_std,
            derive_backup_noise_key(inference_key),
            backup_operator=backup_operator,
        )
        target_heuristic = jnp.where(solved, 0.0, target_heuristic)
        if backup_noise_std is not None:
            hard_heuristic = jnp.where(solved, 0.0, hard_heuristic)
            return None, (target_heuristic, solved, hard_heuristic)
        return None, (target_heuristic, solved)

    _, scanned = jax.lax.scan(
        get_minibatched_datasets,
        None,
        (
            minibatched_solve_configs,
            minibatched_states,
            jax.random.split(key, minibatched_states.shape[0]),
        ),
    )
    if backup_noise_std is not None:
        target_heuristic, solved, hard_heuristic = scanned
        return target_heuristic.reshape((-1,)), solved.reshape((-1,)), hard_heuristic.reshape((-1,))
    target_heuristic, solved = scanned
    return target_heuristic.reshape((-1,)), solved.reshape((-1,)), None


def _get_datasets(
    puzzle: Puzzle,
    preproc_fn: Callable,
    heuristic_model: DistanceModel,
    minibatch_size: int,
    target_heuristic_params: Any,
    heuristic_params: Any,
    shuffled_path: dict[str, Any],
    key: chex.PRNGKey,
    k_max: int,
    temperature: float = 1.0 / 3.0,
    diffusion_cap_slack: float = 0.5,
    backup_noise_std: jax.Array | None = None,
    backup_operator: BackupOperator = "noisy_argmin",
):
    solve_configs = shuffled_path["solve_configs"].reshape((-1,))
    states = shuffled_path["states"].reshape((-1,))

    if heuristic_model.supports_row_independent_inference:
        target_heuristic, is_solved, inverse_indices, hard_target_heuristic = (
            _compute_row_independent_td_targets(
                puzzle,
                preproc_fn,
                heuristic_model,
                minibatch_size,
                target_heuristic_params,
                solve_configs,
                states,
                key,
                backup_noise_std=backup_noise_std,
                backup_operator=backup_operator,
            )
        )
    else:
        target_heuristic, is_solved, hard_target_heuristic = _compute_scan_td_targets(
            puzzle,
            preproc_fn,
            heuristic_model,
            minibatch_size,
            target_heuristic_params,
            solve_configs,
            states,
            key,
            backup_noise_std=backup_noise_std,
            backup_operator=backup_operator,
        )
        inverse_indices = None

    # Cap bootstrap targets with deduplicated trajectory (diffusion) distances plus
    # optional noise slack to suppress overestimation without one-sided truncation bias.
    diffusion_heuristic = _compute_diffusion_distance(
        puzzle,
        solve_configs,
        states,
        is_solved,
        shuffled_path["move_costs"],
        shuffled_path["action_costs"].reshape((-1,)),
        shuffled_path["parent_indices"],
        k_max,
        inverse_indices=inverse_indices,
    )
    cap = diffusion_heuristic + diffusion_cap_slack
    target_heuristic = jnp.minimum(target_heuristic, cap)

    result = {
        "solve_config": solve_configs,
        "state": states,
        "distance": target_heuristic,
    }
    if hard_target_heuristic is not None:
        capped_hard = jnp.minimum(hard_target_heuristic, cap)
        result["backup_shift_ms"] = masked_backup_shift_ms(target_heuristic, capped_hard)
    return result


def _compute_diffusion_distance(
    puzzle: Puzzle,
    solve_configs: Xtructurable,
    states: Xtructurable,
    is_solved: chex.Array,
    move_costs: chex.Array,
    action_costs: chex.Array,
    parent_indices: chex.Array,
    k_max: int,
    inverse_indices: chex.Array | None = None,
):
    raw_move_costs = move_costs.reshape((-1,))
    action_costs = action_costs.reshape((-1,))
    num_unique_states = solve_configs.shape[0]

    if inverse_indices is None:
        _, inverse_indices = xnp.unique_mask(
            _state_key(puzzle, solve_configs, states),
            exact=True,
            return_index=False,
            return_inverse=True,
        )

    return compute_diffusion_targets(
        initial_values=raw_move_costs,
        is_solved=is_solved,
        parent_indices=parent_indices,
        action_costs=action_costs,
        raw_move_costs=raw_move_costs,
        k_max=k_max,
        inverse_indices=inverse_indices,
        num_unique=num_unique_states,
    )


def _get_datasets_with_diffusion_distance(
    puzzle: Puzzle,
    preproc_fn: Callable,
    heuristic_model: DistanceModel,
    minibatch_size: int,
    target_heuristic_params: Any,
    heuristic_params: Any,
    shuffled_path: dict[str, Any],
    key: chex.PRNGKey,
    k_max: int,
    temperature: float = 1.0 / 3.0,
):
    solve_configs = shuffled_path["solve_configs"]
    states = shuffled_path["states"]
    move_costs = shuffled_path["move_costs"]
    action_costs = shuffled_path["action_costs"]

    solve_configs = solve_configs.reshape((-1,))
    states = states.reshape((-1,))
    action_costs = action_costs.reshape((-1,))
    parent_indices = shuffled_path["parent_indices"]

    is_solved = puzzle.batched_is_solved(solve_configs, states, multi_solve_config=True).reshape(
        (-1,)
    )

    target_heuristic = _compute_diffusion_distance(
        puzzle,
        solve_configs,
        states,
        is_solved,
        move_costs,
        action_costs,
        parent_indices,
        k_max,
    )

    return {
        "solve_config": solve_configs,
        "state": states,
        "distance": target_heuristic,
    }


def get_heuristic_dataset_builder(
    puzzle: Puzzle,
    preproc_fn: Callable,
    heuristic_model: DistanceModel,
    dataset_size: int,
    k_max: int,
    dataset_minibatch_size: int,
    using_hindsight_target: bool = True,
    using_triangular_sampling: bool = False,
    n_devices: int = 1,
    temperature: float = 1.0 / 3.0,
    label: str = "td",
    diffusion_warmup_steps: int = 0,
    non_backtracking_steps: int = 3,
    diffusion_cap_slack: float = 0.5,
    use_noisy_argmin: bool = False,
    backup_operator: BackupOperator = "noisy_argmin",
):
    if label not in ("td", "diffusion", "warmup_td"):
        raise ValueError(f"Unknown training label: {label!r}")
    if backup_operator not in ("noisy_argmin", "sparsemax"):
        raise ValueError(f"Unknown backup_operator: {backup_operator!r}")
    if label == "warmup_td" and diffusion_warmup_steps <= 0:
        raise ValueError("label='warmup_td' requires diffusion_warmup_steps > 0")
    if not math.isfinite(diffusion_cap_slack) or diffusion_cap_slack < 0.0:
        raise ValueError(
            f"diffusion_cap_slack must be finite and non-negative, got {diffusion_cap_slack!r}"
        )
    (
        nn_minibatch_size,
        _,
        steps,
        jited_create_shuffled_path,
    ) = prepare_shuffled_path_sampling(
        puzzle=puzzle,
        dataset_size=dataset_size,
        k_max=k_max,
        max_batch_size=262144,
        using_hindsight_target=using_hindsight_target,
        using_triangular_sampling=using_triangular_sampling,
        include_action_costs=True,
        non_backtracking_steps=non_backtracking_steps,
        create_hindsight_target_shuffled_path=create_hindsight_target_shuffled_path,
        create_hindsight_target_triangular_shuffled_path=(
            create_hindsight_target_triangular_shuffled_path
        ),
        create_target_shuffled_path=create_target_shuffled_path,
    )

    base_get_datasets = partial(
        _get_datasets,
        puzzle,
        preproc_fn,
        heuristic_model,
        nn_minibatch_size,
        k_max=k_max,
        temperature=temperature,
        diffusion_cap_slack=float(diffusion_cap_slack),
        backup_operator=backup_operator,
    )
    diffusion_get_datasets = partial(
        _get_datasets_with_diffusion_distance,
        puzzle,
        preproc_fn,
        heuristic_model,
        nn_minibatch_size,
        k_max=k_max,
        temperature=temperature,
    )

    return wrap_dataset_runner(
        dataset_size=dataset_size,
        steps=steps,
        jited_create_shuffled_path=jited_create_shuffled_path,
        base_get_datasets=base_get_datasets,
        diffusion_get_datasets=diffusion_get_datasets,
        should_use_diffusion_fn=make_diffusion_step_selector(
            label=label,
            diffusion_warmup_steps=diffusion_warmup_steps,
        ),
        n_devices=n_devices,
        accepts_backup_noise_std=bool(use_noisy_argmin),
    )
