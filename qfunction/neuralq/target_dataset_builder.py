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
from train_util.util import (
    boltzmann_action_selection,
    derive_backup_noise_key,
    noisy_argmin_backup,
)


def _deduplicate_pairs(
    pairs: Xtructurable,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return collision-checked ``(indices, inverse, count)`` for ``pairs``.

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
    mapping_valid = (
        (count >= 1)
        & (count <= total)
        & jnp.all(
            (inverse >= 0) & (inverse < count) & (representatives >= 0) & (representatives < total)
        )
        & jnp.all(keys == keys[safe_representatives])
    )
    identity = jnp.arange(total, dtype=jnp.int32)
    indices = jnp.where(mapping_valid, indices, identity)
    inverse = jnp.where(mapping_valid, inverse, identity)
    count = jnp.where(mapping_valid, count, jnp.int32(total))
    return indices, inverse, count


def _sample_boltzmann_actions(
    q_values: jax.Array,
    cost: jax.Array,
    subkey: chex.PRNGKey,
    temperature: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    valid_action_mask = jnp.isfinite(cost)
    has_valid_action = jnp.any(valid_action_mask, axis=1)
    q_sum_cost = jnp.where(valid_action_mask, q_values, jnp.inf)

    probs = boltzmann_action_selection(q_sum_cost, temperature=temperature)
    probs = jnp.where(valid_action_mask, probs, 0.0)
    probs_sum = jnp.sum(probs, axis=1, keepdims=True)
    probs = jnp.where(probs_sum > 0.0, probs / (probs_sum + 1e-8), probs)
    uniform_all = jnp.ones_like(probs) / jnp.maximum(probs.shape[1], 1)
    probs = jnp.where(has_valid_action[:, jnp.newaxis], probs, uniform_all)

    idxs = jnp.arange(q_values.shape[1])
    actions = jax.vmap(lambda action_key, p: jax.random.choice(action_key, idxs, p=p))(
        jax.random.split(subkey, q_values.shape[0]), probs
    )
    selected_cost = jnp.take_along_axis(cost, actions[:, jnp.newaxis], axis=1).squeeze(1)
    selected_cost = jnp.where(has_valid_action, selected_cost, 0.0)
    return actions, selected_cost, has_valid_action


def _compute_min_next_q(
    puzzle: Puzzle,
    preproc_fn: Callable,
    q_model: DistanceModel,
    target_q_params: Any,
    q_params: Any,
    chunk_sc: Xtructurable,
    chunk_s_next: Xtructurable,
    target_key: chex.PRNGKey,
    online_key: chex.PRNGKey,
    use_double_dqn: bool,
    backup_noise_std: jax.Array | None = None,
    noise_key: chex.PRNGKey | None = None,
) -> tuple[jax.Array, jax.Array]:
    _, neighbor_cost = puzzle.batched_get_neighbours(
        chunk_sc,
        chunk_s_next,
        filleds=jnp.ones(chunk_sc.shape[0]),
        multi_solve_config=True,
    )
    neighbor_cost = jnp.transpose(neighbor_cost, (1, 0))
    neighbor_valid_mask = jnp.isfinite(neighbor_cost)
    has_valid_neighbor = jnp.any(neighbor_valid_mask, axis=1)

    preproc_neighbors = jax.vmap(preproc_fn)(chunk_sc, chunk_s_next)
    q = q_model.apply(
        target_q_params,
        preproc_neighbors,
        training=False,
        rngs={"params": target_key},
    )
    q = jnp.nan_to_num(q, posinf=1e6, neginf=-1e6)
    q_next = jnp.where(neighbor_valid_mask, q, jnp.inf)

    if use_double_dqn:
        q_online = q_model.apply(
            q_params,
            preproc_neighbors,
            training=False,
            rngs={"params": online_key},
        )
        q_online = jnp.nan_to_num(q_online, posinf=1e6, neginf=-1e6)
        selection_q = jnp.where(neighbor_valid_mask, q_online, jnp.inf)
        best_actions = jnp.argmin(selection_q, axis=1)
        hard_next_q = jnp.take_along_axis(q_next, best_actions[:, jnp.newaxis], axis=1).squeeze(1)
    else:
        selection_q = q_next
        hard_next_q = jnp.min(q_next, axis=1)

    if backup_noise_std is not None:
        resolved_noise_key = (
            noise_key if noise_key is not None else derive_backup_noise_key(target_key)
        )
        noisy_next_q = noisy_argmin_backup(
            selection_q, q_next, noise_std=backup_noise_std, key=resolved_noise_key, axis=1
        )
    else:
        noisy_next_q = hard_next_q

    hard_next_q = jnp.where(has_valid_neighbor, jnp.maximum(hard_next_q, 0.0), 0.0)
    noisy_next_q = jnp.where(has_valid_neighbor, jnp.maximum(noisy_next_q, 0.0), 0.0)
    return noisy_next_q, hard_next_q


def _compute_row_independent_policy_targets(
    puzzle: Puzzle,
    preproc_fn: Callable,
    SolveConfigsAndStates: type[Xtructurable],
    q_model: DistanceModel,
    minibatch_size: int,
    target_q_params: Any,
    q_params: Any,
    solve_configs: Xtructurable,
    states: Xtructurable,
    key: chex.PRNGKey,
    temperature: float,
    use_double_dqn: bool,
    backup_noise_std: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    total = solve_configs.shape[0]
    is_solved = puzzle.batched_is_solved(solve_configs, states, multi_solve_config=True).reshape(
        (-1,)
    )
    state_pairs = SolveConfigsAndStates(solveconfigs=solve_configs, states=states)
    unique_state_indices, inverse_state_indices, unique_state_count = _deduplicate_pairs(
        state_pairs
    )

    def eval_online_q(
        chunk_sc: Xtructurable, chunk_st: Xtructurable, chunk_key: chex.PRNGKey
    ) -> jax.Array:
        preproc = jax.vmap(preproc_fn)(chunk_sc, chunk_st)
        q_vals = q_model.apply(q_params, preproc, training=False, rngs={"params": chunk_key})
        return jnp.nan_to_num(q_vals, posinf=1e6, neginf=-1e6)

    q_spec = jax.eval_shape(
        eval_online_q, solve_configs[:minibatch_size], states[:minibatch_size], key
    )

    def q_state_cond(carry):
        chunk_idx, _ = carry
        return chunk_idx * minibatch_size < unique_state_count

    def q_state_body(carry):
        chunk_idx, unique_q = carry
        offset = chunk_idx * minibatch_size
        selected = jax.lax.dynamic_slice(unique_state_indices, (offset,), (minibatch_size,))
        safe_selected = jnp.clip(selected, 0, total - 1)
        chunk_q = eval_online_q(
            solve_configs[safe_selected],
            states[safe_selected],
            jax.random.fold_in(key, chunk_idx),
        )
        unique_q = jax.lax.dynamic_update_slice(unique_q, chunk_q, (offset, 0))
        return chunk_idx + 1, unique_q

    _, unique_state_q = jax.lax.while_loop(
        q_state_cond,
        q_state_body,
        (jnp.int32(0), jnp.zeros((total, q_spec.shape[1]), dtype=q_spec.dtype)),
    )

    minibatched_solve_configs = solve_configs.reshape((-1, minibatch_size))
    minibatched_states = states.reshape((-1, minibatch_size))
    minibatched_inv_states = inverse_state_indices.reshape((-1, minibatch_size))

    def sample_actions_chunk(scan_key, vals):
        # Preserve the 3-way PRNG split cadence so per-row Boltzmann action sampling
        # matches the non-deduplicated scan path identically.
        scan_key, subkey, _ = jax.random.split(scan_key, 3)
        chunk_sc, chunk_st, chunk_inv = vals
        neighbors, cost = puzzle.batched_get_neighbours(
            chunk_sc, chunk_st, filleds=jnp.ones(minibatch_size), multi_solve_config=True
        )
        actions, selected_cost, has_valid_action = _sample_boltzmann_actions(
            unique_state_q[chunk_inv], jnp.transpose(cost, (1, 0)), subkey, temperature
        )
        selected_neighbors = jax.tree_util.tree_map(
            lambda leaf: leaf[actions, jnp.arange(minibatch_size)],
            neighbors,
        )
        return scan_key, (actions, selected_neighbors, selected_cost, has_valid_action)

    next_key, (actions, selected_neighbors, selected_cost, has_valid_action) = jax.lax.scan(
        sample_actions_chunk,
        key,
        (minibatched_solve_configs, minibatched_states, minibatched_inv_states),
    )
    actions = actions.reshape((-1,))
    selected_neighbors = selected_neighbors.reshape((-1,))
    selected_cost = selected_cost.reshape((-1,))
    has_valid_action = has_valid_action.reshape((-1,))

    next_is_solved = puzzle.batched_is_solved(
        solve_configs, selected_neighbors, multi_solve_config=True
    ).reshape((-1,))
    next_pairs = SolveConfigsAndStates(solveconfigs=solve_configs, states=selected_neighbors)
    unique_next_indices, inverse_next_indices, _ = _deduplicate_pairs(next_pairs)

    # Evaluate next-state transitions and Q(s') only for unique (solve_config, s') groups
    # referenced by at least one active row; solved or dead-end rows mask min_next_q to 0.
    row_needs_next_q = (~is_solved) & has_valid_action & (~next_is_solved)
    group_needs_eval = (
        jnp.zeros((total,), dtype=jnp.bool_)
        .at[jnp.where(row_needs_next_q, inverse_next_indices, total)]
        .set(True, mode="drop")
    )
    eval_next_count = jnp.sum(group_needs_eval, dtype=jnp.int32)
    group_ids = jnp.arange(total, dtype=jnp.int32)
    eval_next_slots = jnp.maximum(jnp.cumsum(group_needs_eval.astype(jnp.int32)) - 1, 0)
    active_next_groups = (
        jnp.full((total,), total, dtype=jnp.int32)
        .at[eval_next_slots]
        .min(jnp.where(group_needs_eval, group_ids, total))
    )
    safe_unique_next_indices = jnp.clip(unique_next_indices, 0, total - 1)
    target_root_key, online_root_key = jax.random.split(next_key)

    min_next_q_dtype = jax.eval_shape(
        lambda sc, s_next, tk, ok: _compute_min_next_q(
            puzzle,
            preproc_fn,
            q_model,
            target_q_params,
            q_params,
            sc,
            s_next,
            tk,
            ok,
            use_double_dqn,
            backup_noise_std=backup_noise_std,
            noise_key=derive_backup_noise_key(tk),
        )[0],
        solve_configs[:minibatch_size],
        selected_neighbors[:minibatch_size],
        target_root_key,
        online_root_key,
    ).dtype

    def q_next_cond(carry):
        chunk_idx = carry[0]
        return chunk_idx * minibatch_size < eval_next_count

    def q_next_body(carry):
        if backup_noise_std is not None:
            chunk_idx, unique_min_next_q, unique_hard_next_q = carry
        else:
            chunk_idx, unique_min_next_q = carry
            unique_hard_next_q = None
        offset = chunk_idx * minibatch_size
        chunk_groups = jax.lax.dynamic_slice(active_next_groups, (offset,), (minibatch_size,))
        slot_valid = chunk_groups < total
        safe_groups = jnp.where(slot_valid, chunk_groups, chunk_groups[0])
        chunk_rows = safe_unique_next_indices[safe_groups]
        chunk_min_next_q, chunk_hard_next_q = _compute_min_next_q(
            puzzle,
            preproc_fn,
            q_model,
            target_q_params,
            q_params,
            solve_configs[chunk_rows],
            selected_neighbors[chunk_rows],
            jax.random.fold_in(target_root_key, chunk_idx),
            jax.random.fold_in(online_root_key, chunk_idx),
            use_double_dqn,
            backup_noise_std=backup_noise_std,
            noise_key=derive_backup_noise_key(target_root_key, chunk_idx),
        )
        unique_min_next_q = unique_min_next_q.at[chunk_groups].set(chunk_min_next_q, mode="drop")
        if unique_hard_next_q is not None:
            unique_hard_next_q = unique_hard_next_q.at[chunk_groups].set(
                chunk_hard_next_q, mode="drop"
            )
            return chunk_idx + 1, unique_min_next_q, unique_hard_next_q
        return chunk_idx + 1, unique_min_next_q

    zeros = jnp.zeros((total,), dtype=min_next_q_dtype)
    if backup_noise_std is not None:
        _, unique_min_next_q, unique_hard_next_q = jax.lax.while_loop(
            q_next_cond, q_next_body, (jnp.int32(0), zeros, zeros)
        )
    else:
        _, unique_min_next_q = jax.lax.while_loop(q_next_cond, q_next_body, (jnp.int32(0), zeros))
        unique_hard_next_q = None

    selected_neighbors_solved = jnp.logical_or(next_is_solved, jnp.logical_not(has_valid_action))
    target_q = selected_cost + jnp.where(
        selected_neighbors_solved, 0.0, unique_min_next_q[inverse_next_indices]
    )
    target_q = jnp.where(is_solved, 0.0, target_q)
    target_q = jnp.where(has_valid_action, target_q, 0.0)

    hard_target_q: jax.Array | None = None
    if unique_hard_next_q is not None:
        hard_target_q = selected_cost + jnp.where(
            selected_neighbors_solved, 0.0, unique_hard_next_q[inverse_next_indices]
        )
        hard_target_q = jnp.where(is_solved, 0.0, hard_target_q)
        hard_target_q = jnp.where(has_valid_action, hard_target_q, 0.0).reshape((-1, 1))

    return (
        target_q.reshape((-1, 1)),
        actions.reshape((-1, 1)),
        is_solved,
        inverse_state_indices,
        hard_target_q,
    )


def _compute_scan_policy_targets(
    puzzle: Puzzle,
    preproc_fn: Callable,
    q_model: DistanceModel,
    minibatch_size: int,
    target_q_params: Any,
    q_params: Any,
    solve_configs: Xtructurable,
    states: Xtructurable,
    key: chex.PRNGKey,
    temperature: float,
    use_double_dqn: bool,
    backup_noise_std: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    minibatched_solve_configs = solve_configs.reshape((-1, minibatch_size))
    minibatched_states = states.reshape((-1, minibatch_size))

    def get_minibatched_datasets(scan_key, vals):
        scan_key, subkey, model_key = jax.random.split(scan_key, 3)
        policy_key, target_key, online_key = jax.random.split(model_key, 3)
        chunk_sc, chunk_st = vals
        solved = puzzle.batched_is_solved(chunk_sc, chunk_st, multi_solve_config=True)

        preproc = jax.vmap(preproc_fn)(chunk_sc, chunk_st)
        q_values = q_model.apply(q_params, preproc, training=False, rngs={"params": policy_key})
        q_values = jnp.nan_to_num(q_values, posinf=1e6, neginf=-1e6)
        neighbors, cost = puzzle.batched_get_neighbours(
            chunk_sc, chunk_st, filleds=jnp.ones(minibatch_size), multi_solve_config=True
        )
        actions, selected_cost, has_valid_action = _sample_boltzmann_actions(
            q_values, jnp.transpose(cost, (1, 0)), subkey, temperature
        )
        selected_neighbors = jax.tree_util.tree_map(
            lambda leaf: leaf[actions, jnp.arange(minibatch_size)],
            neighbors,
        )
        selected_neighbors_solved = puzzle.batched_is_solved(
            chunk_sc, selected_neighbors, multi_solve_config=True
        )
        selected_neighbors_solved = jnp.logical_or(
            selected_neighbors_solved, jnp.logical_not(has_valid_action)
        )
        min_next_q, hard_next_q = _compute_min_next_q(
            puzzle,
            preproc_fn,
            q_model,
            target_q_params,
            q_params,
            chunk_sc,
            selected_neighbors,
            target_key,
            online_key,
            use_double_dqn,
            backup_noise_std=backup_noise_std,
            noise_key=derive_backup_noise_key(target_key),
        )
        target_q = selected_cost + jnp.where(selected_neighbors_solved, 0.0, min_next_q)
        target_q = jnp.where(solved, 0.0, target_q)
        target_q = jnp.where(has_valid_action, target_q, 0.0)
        if backup_noise_std is not None:
            hard_target_q = selected_cost + jnp.where(selected_neighbors_solved, 0.0, hard_next_q)
            hard_target_q = jnp.where(solved, 0.0, hard_target_q)
            hard_target_q = jnp.where(has_valid_action, hard_target_q, 0.0)
            return scan_key, (target_q, actions, solved, hard_target_q)
        return scan_key, (target_q, actions, solved)

    _, scanned = jax.lax.scan(
        get_minibatched_datasets,
        key,
        (minibatched_solve_configs, minibatched_states),
    )
    if backup_noise_std is not None:
        target_q, actions, solved, hard_target_q = scanned
        return (
            target_q.reshape((-1, 1)),
            actions.reshape((-1, 1)),
            solved.reshape((-1,)),
            hard_target_q.reshape((-1, 1)),
        )
    target_q, actions, solved = scanned
    return target_q.reshape((-1, 1)), actions.reshape((-1, 1)), solved.reshape((-1,)), None


def _get_datasets_with_policy(
    puzzle: Puzzle,
    preproc_fn: Callable,
    SolveConfigsAndStatesAndActions: type[Xtructurable],
    SolveConfigsAndStates: type[Xtructurable],
    q_model: DistanceModel,
    minibatch_size: int,
    target_q_params: Any,
    q_params: Any,
    shuffled_path: dict[str, Any],
    key: chex.PRNGKey,
    k_max: int,
    temperature: float = 1.0 / 3.0,
    use_double_dqn: bool = False,
    diffusion_cap_slack: float = 0.2,
    backup_noise_std: jax.Array | None = None,
):
    solve_configs = shuffled_path["solve_configs"].reshape((-1,))
    states = shuffled_path["states"].reshape((-1,))

    if isinstance(q_model, DistanceModel) and q_model.supports_row_independent_inference:
        target_q, actions, is_solved, inverse_state_indices, hard_target_q = (
            _compute_row_independent_policy_targets(
                puzzle,
                preproc_fn,
                SolveConfigsAndStates,
                q_model,
                minibatch_size,
                target_q_params,
                q_params,
                solve_configs,
                states,
                key,
                temperature,
                use_double_dqn,
                backup_noise_std=backup_noise_std,
            )
        )
    else:
        target_q, actions, is_solved, hard_target_q = _compute_scan_policy_targets(
            puzzle,
            preproc_fn,
            q_model,
            minibatch_size,
            target_q_params,
            q_params,
            solve_configs,
            states,
            key,
            temperature,
            use_double_dqn,
            backup_noise_std=backup_noise_std,
        )
        inverse_state_indices = None

    trajectory_actions = shuffled_path["actions"].reshape((-1, 1))
    diffusion_q = _compute_diffusion_q(
        solve_configs,
        states,
        is_solved,
        trajectory_actions,
        shuffled_path["move_costs"],
        shuffled_path["action_costs"].reshape((-1, 1)),
        shuffled_path["parent_indices"],
        SolveConfigsAndStatesAndActions,
        SolveConfigsAndStates,
        k_max,
        inverse_state_indices=inverse_state_indices,
    )
    # Diffusion Q values describe the trajectory action; cap only rows where the
    # sampled action matches it, with optional slack to avoid one-sided noise truncation.
    same_action = actions == trajectory_actions
    cap = diffusion_q + diffusion_cap_slack
    target_q = jnp.where(same_action, jnp.minimum(target_q, cap), target_q)

    result = {
        "solve_config": solve_configs,
        "state": states,
        "distance": target_q,
        "action": actions,
    }
    if hard_target_q is not None:
        capped_hard_q = jnp.where(same_action, jnp.minimum(hard_target_q, cap), hard_target_q)
        result["backup_shift_ms"] = jnp.mean(
            jnp.square(target_q.astype(jnp.float32) - capped_hard_q.astype(jnp.float32))
        )
    return result


def _compute_diffusion_q(
    solve_configs: Xtructurable,
    states: Xtructurable,
    is_solved: chex.Array,
    trajectory_actions: chex.Array,
    move_costs: chex.Array,
    action_costs: chex.Array,
    parent_indices: chex.Array,
    SolveConfigsAndStatesAndActions: type[Xtructurable],
    SolveConfigsAndStates: type[Xtructurable],
    k_max: int,
    inverse_state_indices: chex.Array | None = None,
):
    raw_move_costs = move_costs.reshape((-1,))
    num_rows = solve_configs.shape[0]
    solve_configs_and_states_and_actions = SolveConfigsAndStatesAndActions(
        solveconfigs=solve_configs,
        states=states,
        actions=trajectory_actions.astype(jnp.int32),
    )

    _, inverse_indices = xnp.unique_mask(
        val=solve_configs_and_states_and_actions,
        return_index=False,
        return_inverse=True,
    )

    if inverse_state_indices is None:
        solve_configs_and_states = SolveConfigsAndStates(
            solveconfigs=solve_configs,
            states=states,
        )
        _, inverse_state_indices = xnp.unique_mask(
            val=solve_configs_and_states,
            return_index=False,
            return_inverse=True,
        )

    return compute_diffusion_targets(
        initial_values=raw_move_costs[:, jnp.newaxis],
        is_solved=is_solved,
        parent_indices=parent_indices,
        action_costs=action_costs,
        raw_move_costs=raw_move_costs,
        k_max=k_max,
        inverse_indices=inverse_indices,
        num_unique=num_rows,
        inverse_state_indices=inverse_state_indices,
        num_unique_states=num_rows,
    )


def _get_datasets_with_diffusion_distance(
    puzzle: Puzzle,
    preproc_fn: Callable,
    SolveConfigsAndStatesAndActions: type[Xtructurable],
    SolveConfigsAndStates: type[Xtructurable],
    q_model: DistanceModel,
    minibatch_size: int,
    target_q_params: Any,
    q_params: Any,
    shuffled_path: dict[str, Any],
    key: chex.PRNGKey,
    k_max: int,
    temperature: float = 1.0 / 3.0,
    use_double_dqn: bool = False,
):
    trajectory_actions = shuffled_path["actions"].reshape((-1, 1))
    solve_configs = shuffled_path["solve_configs"]
    states = shuffled_path["states"]
    move_costs = shuffled_path["move_costs"]
    action_costs = shuffled_path["action_costs"].reshape((-1, 1))
    parent_indices = shuffled_path["parent_indices"]

    # Flatten strictly for compute_diffusion logic inside
    solve_configs_flat = solve_configs.reshape((-1,))
    states_flat = states.reshape((-1,))

    is_solved = puzzle.batched_is_solved(
        solve_configs_flat, states_flat, multi_solve_config=True
    ).reshape((-1,))

    target_q = _compute_diffusion_q(
        solve_configs_flat,
        states_flat,
        is_solved,
        trajectory_actions,
        move_costs,
        action_costs,
        parent_indices,
        SolveConfigsAndStatesAndActions,
        SolveConfigsAndStates,
        k_max,
    )

    return {
        "solve_config": solve_configs_flat,
        "state": states_flat,
        "distance": target_q,
        "action": trajectory_actions,
    }


def get_qfunction_dataset_builder(
    puzzle: Puzzle,
    preproc_fn: Callable,
    q_model: DistanceModel,
    dataset_size: int,
    k_max: int,
    dataset_minibatch_size: int,
    using_hindsight_target: bool = True,
    using_triangular_sampling: bool = False,
    n_devices: int = 1,
    temperature: float = 1.0 / 3.0,
    use_double_dqn: bool = False,
    label: str = "td",
    diffusion_warmup_steps: int = 0,
    non_backtracking_steps: int = 3,
    diffusion_cap_slack: float = 0.2,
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
        include_action_costs=False,
        non_backtracking_steps=non_backtracking_steps,
        create_hindsight_target_shuffled_path=create_hindsight_target_shuffled_path,
        create_hindsight_target_triangular_shuffled_path=(
            create_hindsight_target_triangular_shuffled_path
        ),
        create_target_shuffled_path=create_target_shuffled_path,
    )

    class SolveConfigsAndStatesAndActions(Xtructurable):
        solveconfigs: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.SolveConfig)]
        states: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.State)]
        actions: Annotated[jax.Array, FieldDescriptor.tensor(dtype=jnp.int32, shape=(1,))]

    class SolveConfigsAndStates(Xtructurable):
        solveconfigs: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.SolveConfig)]
        states: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.State)]

    base_get_datasets = partial(
        _get_datasets_with_policy,
        puzzle,
        preproc_fn,
        SolveConfigsAndStatesAndActions,
        SolveConfigsAndStates,
        q_model,
        nn_minibatch_size,
        k_max=k_max,
        temperature=temperature,
        use_double_dqn=use_double_dqn,
        diffusion_cap_slack=float(diffusion_cap_slack),
    )
    diffusion_get_datasets = partial(
        _get_datasets_with_diffusion_distance,
        puzzle,
        preproc_fn,
        SolveConfigsAndStatesAndActions,
        SolveConfigsAndStates,
        q_model,
        nn_minibatch_size,
        k_max=k_max,
        temperature=temperature,
        use_double_dqn=use_double_dqn,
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
