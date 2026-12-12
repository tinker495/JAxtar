import math
from functools import partial
from typing import Annotated, Any, Callable

import chex
import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import FieldDescriptor, Xtructurable

from neural_util.basemodel import DistanceModel
from train_util.sampling import (
    compute_diffusion_targets,
    make_diffusion_step_selector,
    prepare_shuffled_path_sampling,
    wrap_dataset_runner,
)
from train_util.trajectory_dataset_adapter import (
    create_hindsight_target_shuffled_path,
    create_hindsight_target_triangular_shuffled_path,
    create_target_shuffled_path,
)
from train_util.util import derive_backup_noise_key, noisy_argmin_backup


def _deduplicate_pairs(
    pairs: Xtructurable,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return collision-checked ``(mask, indices, inverse, count)`` for ``pairs``.

    ``xnp.unique_mask`` hashes wide keys to 128 bits, so we verify exact
    ``uint32ed`` equality against each row's representative and fall back to
    the identity mapping on any mismatch. Because ``preproc_fn`` is a pure
    function of ``(solve_config, state)`` whose full bit representation is
    encoded in ``uint32ed``, key equality guarantees identical preprocessed
    inputs without materializing feature arrays for comparison.
    """
    total = pairs.shape[0]
    mask, indices, inverse = xnp.unique_mask(pairs, return_index=True, return_inverse=True)
    count = jnp.sum(mask, dtype=jnp.int32)
    keys = pairs.uint32ed
    representatives = indices[jnp.clip(inverse, 0, total - 1)]
    safe_representatives = jnp.clip(representatives, 0, total - 1)
    identity = jnp.arange(total, dtype=jnp.int32)
    mapping_valid = (
        (count >= 1)
        & (count <= total)
        & jnp.all(
            (inverse >= 0) & (inverse < count) & (representatives >= 0) & (representatives < total)
        )
        & jnp.all(mask == (identity == representatives))
        & jnp.all(keys == keys[safe_representatives])
    )
    mask = jnp.where(mapping_valid, mask, jnp.ones((total,), dtype=jnp.bool_))
    indices = jnp.where(mapping_valid, indices, identity)
    inverse = jnp.where(mapping_valid, inverse, identity)
    count = jnp.where(mapping_valid, count, jnp.int32(total))
    return mask, indices, inverse, count


def _infer_neighbor_heuristics(
    model: DistanceModel,
    preproc_fn: Callable,
    solve_configs: Xtructurable,
    neighbors: Xtructurable,
    SolveConfigsAndStates: type[Xtructurable],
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
    pairs = SolveConfigsAndStates(
        solveconfigs=jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (actions, *leaf.shape)).reshape(
                (total, *leaf.shape[1:])
            ),
            solve_configs,
        ),
        states=flat_neighbors,
    )
    _, indices, inverse, count = _deduplicate_pairs(pairs)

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
    backup_noise_std: jax.Array | None,
    noise_key: chex.PRNGKey,
) -> tuple[jax.Array, jax.Array]:
    candidates = jnp.maximum(heur + cost, cost)
    hard = jnp.min(candidates, axis=0)
    if backup_noise_std is None:
        return hard, hard
    noisy = noisy_argmin_backup(
        candidates,
        candidates,
        noise_std=backup_noise_std,
        key=noise_key,
        axis=0,
    )
    return noisy, hard


def _compute_row_independent_td_targets(
    puzzle: Puzzle,
    preproc_fn: Callable,
    SolveConfigsAndStates: type[Xtructurable],
    heuristic_model: DistanceModel,
    minibatch_size: int,
    target_heuristic_params: Any,
    solve_configs: Xtructurable,
    states: Xtructurable,
    key: chex.PRNGKey,
    backup_noise_std: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    total = solve_configs.shape[0]
    is_solved = puzzle.batched_is_solved(solve_configs, states, multi_solve_config=True).reshape(
        (-1,)
    )
    pairs = SolveConfigsAndStates(solveconfigs=solve_configs, states=states)
    unique_mask, _, inverse_indices, _ = _deduplicate_pairs(pairs)

    # Compact unsolved unique representatives in original trajectory order rather than
    # hash-sorted unique_indices order so adjacent trajectory states stay in the same
    # chunk and maximize within-chunk neighbor deduplication.
    active_mask = unique_mask & (~is_solved)
    eval_count = jnp.sum(active_mask, dtype=jnp.int32)
    identity = jnp.arange(total, dtype=jnp.int32)
    eval_slots = jnp.maximum(jnp.cumsum(active_mask.astype(jnp.int32)) - 1, 0)
    active_rows = (
        jnp.full((total,), total, dtype=jnp.int32)
        .at[eval_slots]
        .min(jnp.where(active_mask, identity, total))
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
            heuristic_model,
            preproc_fn,
            chunk_sc,
            neighbors,
            SolveConfigsAndStates,
            compute_heur_for_action,
            jax.random.fold_in(key, chunk_idx),
        )
        # Share one backup-noise draw per deduplicated unique state per batch to keep
        # deduplication zero-overhead while still resampling freshly every iteration.
        chunk_targets, chunk_hard = _reduce_td_candidates(
            heur,
            cost,
            backup_noise_std,
            derive_backup_noise_key(key, chunk_idx),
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
    SolveConfigsAndStates: type[Xtructurable],
    heuristic_model: DistanceModel,
    minibatch_size: int,
    target_heuristic_params: Any,
    solve_configs: Xtructurable,
    states: Xtructurable,
    key: chex.PRNGKey,
    backup_noise_std: jax.Array | None = None,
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
            heuristic_model,
            preproc_fn,
            chunk_sc,
            neighbors,
            SolveConfigsAndStates,
            compute_heur_for_action,
            inference_key,
        )
        target_heuristic, hard_heuristic = _reduce_td_candidates(
            heur,
            cost,
            backup_noise_std,
            derive_backup_noise_key(inference_key),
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
    SolveConfigsAndStates: type[Xtructurable],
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
):
    solve_configs = shuffled_path["solve_configs"].reshape((-1,))
    states = shuffled_path["states"].reshape((-1,))

    if heuristic_model.supports_row_independent_inference:
        target_heuristic, is_solved, inverse_indices, hard_target_heuristic = (
            _compute_row_independent_td_targets(
                puzzle,
                preproc_fn,
                SolveConfigsAndStates,
                heuristic_model,
                minibatch_size,
                target_heuristic_params,
                solve_configs,
                states,
                key,
                backup_noise_std=backup_noise_std,
            )
        )
    else:
        target_heuristic, is_solved, hard_target_heuristic = _compute_scan_td_targets(
            puzzle,
            preproc_fn,
            SolveConfigsAndStates,
            heuristic_model,
            minibatch_size,
            target_heuristic_params,
            solve_configs,
            states,
            key,
            backup_noise_std=backup_noise_std,
        )
        inverse_indices = None

    # Cap bootstrap targets with deduplicated trajectory (diffusion) distances plus
    # optional noise slack to suppress overestimation without one-sided truncation bias.
    diffusion_heuristic = _compute_diffusion_distance(
        solve_configs,
        states,
        is_solved,
        shuffled_path["move_costs"],
        shuffled_path["action_costs"].reshape((-1,)),
        shuffled_path["parent_indices"],
        SolveConfigsAndStates,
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
        result["backup_shift_ms"] = jnp.mean(
            jnp.square(target_heuristic.astype(jnp.float32) - capped_hard.astype(jnp.float32))
        )
    return result


def _compute_diffusion_distance(
    solve_configs: Xtructurable,
    states: Xtructurable,
    is_solved: chex.Array,
    move_costs: chex.Array,
    action_costs: chex.Array,
    parent_indices: chex.Array,
    SolveConfigsAndStates: type[Xtructurable],
    k_max: int,
    inverse_indices: chex.Array | None = None,
):
    raw_move_costs = move_costs.reshape((-1,))
    action_costs = action_costs.reshape((-1,))
    num_unique_states = solve_configs.shape[0]

    if inverse_indices is None:
        solve_configs_and_states = SolveConfigsAndStates(solveconfigs=solve_configs, states=states)
        _, inverse_indices = xnp.unique_mask(
            val=solve_configs_and_states,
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
    SolveConfigsAndStates: type[Xtructurable],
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
        solve_configs,
        states,
        is_solved,
        move_costs,
        action_costs,
        parent_indices,
        SolveConfigsAndStates,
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
):
    if label not in ("td", "diffusion", "warmup_td"):
        raise ValueError(f"Unknown training label: {label!r}")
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

    class SolveConfigsAndStates(Xtructurable):
        solveconfigs: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.SolveConfig)]
        states: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.State)]

    base_get_datasets = partial(
        _get_datasets,
        puzzle,
        preproc_fn,
        SolveConfigsAndStates,
        heuristic_model,
        nn_minibatch_size,
        k_max=k_max,
        temperature=temperature,
        diffusion_cap_slack=float(diffusion_cap_slack),
    )
    diffusion_get_datasets = partial(
        _get_datasets_with_diffusion_distance,
        puzzle,
        preproc_fn,
        SolveConfigsAndStates,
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
