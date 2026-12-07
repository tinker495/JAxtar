import math
from functools import partial
from typing import Any, Callable

import chex
import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from xtructure import Xtructurable


def minibatch_datasets(
    *train_datasets: Xtructurable | chex.Array,
    data_size: int,
    batch_size: int,
    minibatch_size: int,
    key: chex.PRNGKey = jax.random.PRNGKey(0),
    paired_edges: bool = False,
):
    if paired_edges:
        if minibatch_size % 2 != 0:
            raise ValueError(
                f"paired_edges=True requires an even minibatch_size, got {minibatch_size}."
            )
        if data_size < 2:
            raise ValueError(f"paired_edges=True requires data_size >= 2, got {data_size}.")
        key_parity, key_perm, key_fill = jax.random.split(key, 3)
        offset = jax.random.randint(key_parity, (), 0, 2, dtype=jnp.int32)
        num_pairs = data_size // 2
        # Shift disjoint 2-state blocks by 0 or 1 so both even and odd trajectory edges
        # receive coverage across epochs while keeping static JAX shapes.
        pair_starts = jnp.minimum(
            jnp.arange(0, num_pairs * 2, 2, dtype=jnp.int32) + offset,
            data_size - 2,
        )
        pairs_needed = batch_size * (minibatch_size // 2)
        fill_pairs = max(0, pairs_needed - num_pairs)
        perm_starts = jax.random.permutation(key_perm, pair_starts)
        if fill_pairs > 0:
            extra_idx = jax.random.randint(key_fill, (fill_pairs,), 0, num_pairs)
            selected_starts = jnp.concatenate([perm_starts, pair_starts[extra_idx]], axis=0)
        else:
            selected_starts = perm_starts[:pairs_needed]
        batch_indexs_replay = jnp.stack([selected_starts, selected_starts + 1], axis=-1).reshape(
            (batch_size, minibatch_size)
        )
    else:
        key_perm_replay, key_fill_replay = jax.random.split(key)
        batch_indexs_replay = jnp.concatenate(
            [
                jax.random.permutation(key_perm_replay, jnp.arange(data_size)),
                jax.random.randint(
                    key_fill_replay,
                    (batch_size * minibatch_size - data_size,),
                    0,
                    data_size,
                ),
            ],
            axis=0,
        )
        batch_indexs_replay = jnp.reshape(batch_indexs_replay, (batch_size, minibatch_size))

    batched_train_datasets = []
    for train_dataset in train_datasets:
        if isinstance(train_dataset, Xtructurable):
            batched_train_dataset = xnp.take(train_dataset, batch_indexs_replay, axis=0)
        else:
            batched_train_dataset = jnp.take(train_dataset, batch_indexs_replay, axis=0)
        batched_train_datasets.append(batched_train_dataset)
    return tuple(batched_train_datasets)


def calculate_dataset_params(dataset_size: int, k_max: int, max_batch_size: int):
    """Calculate optimal minibatch size and shuffle parameters for dataset generation."""
    # Calculate optimal nn_minibatch_size
    # It must be <= max_batch_size and divide dataset_size
    n_batches = math.ceil(dataset_size / max_batch_size)
    while dataset_size % n_batches != 0:
        n_batches += 1
    nn_minibatch_size = dataset_size // n_batches

    # Calculate optimal shuffle_parallel and steps to respect max_batch_size
    max_shuffle_parallel = max(1, int(max_batch_size / k_max))
    needed_trajectories = math.ceil(dataset_size / k_max)
    shuffle_parallel = min(needed_trajectories, max_shuffle_parallel)
    steps = math.ceil(needed_trajectories / shuffle_parallel)

    return nn_minibatch_size, shuffle_parallel, steps


def prepare_shuffled_path_sampling(
    *,
    puzzle: Any,
    dataset_size: int,
    k_max: int,
    max_batch_size: int,
    using_hindsight_target: bool,
    using_triangular_sampling: bool,
    include_action_costs: bool,
    non_backtracking_steps: int,
    create_hindsight_target_shuffled_path: Callable,
    create_hindsight_target_triangular_shuffled_path: Callable,
    create_target_shuffled_path: Callable,
):
    """Build the shared shuffled-path sampler used by distance dataset builders."""
    if non_backtracking_steps < 0:
        raise ValueError("non_backtracking_steps must be non-negative")
    non_backtracking_steps = int(non_backtracking_steps)
    nn_minibatch_size, shuffle_parallel, steps = calculate_dataset_params(
        dataset_size, k_max, max_batch_size
    )

    if using_hindsight_target:
        create_fn = (
            create_hindsight_target_triangular_shuffled_path
            if using_triangular_sampling
            else create_hindsight_target_shuffled_path
        )
    else:
        create_fn = create_target_shuffled_path

    create_shuffled_path_fn = partial(
        create_fn,
        puzzle,
        k_max,
        shuffle_parallel,
        include_action_costs,
        non_backtracking_steps=non_backtracking_steps,
    )
    return nn_minibatch_size, shuffle_parallel, steps, jax.jit(create_shuffled_path_fn)


def make_diffusion_step_selector(
    *,
    label: str,
    diffusion_warmup_steps: int,
) -> Callable[[int], bool]:
    if label == "warmup_td":
        return lambda step: step < diffusion_warmup_steps
    use_diffusion = label == "diffusion"
    return lambda _step: use_diffusion


def resolve_trajectory_edge_costs(
    parent_indices: chex.Array,
    action_costs: chex.Array,
    raw_move_costs: chex.Array,
) -> chex.Array:
    """Resolve child-to-parent forward edge costs aligned with trajectory parent pointers."""
    action_costs = jnp.asarray(action_costs)
    raw_move_costs = jnp.asarray(raw_move_costs).reshape((-1,))
    dataset_size = raw_move_costs.shape[0]
    is_1d = action_costs.ndim == 1
    action_costs_2d = action_costs[:, jnp.newaxis] if is_1d else action_costs

    idx = jnp.arange(dataset_size, dtype=parent_indices.dtype)
    valid_parent = (parent_indices >= 0) & (parent_indices < dataset_size)
    safe_parent_indices = jnp.where(valid_parent, parent_indices, dataset_size)

    parent_is_behind = (safe_parent_indices < idx) & valid_parent
    behind_ratio = jnp.sum(parent_is_behind).astype(jnp.float32) / jnp.maximum(
        jnp.sum(valid_parent).astype(jnp.float32), 1.0
    )
    default_use_parent_indexed_costs = behind_ratio > 0.5

    padded_action_costs = jnp.pad(action_costs_2d, ((0, 1), (0, 0)), constant_values=0.0)
    padded_move_costs = jnp.pad(raw_move_costs, (0, 1), constant_values=0.0)

    parent_move_costs = padded_move_costs[safe_parent_indices][:, jnp.newaxis]
    parent_aligned_costs = padded_action_costs[safe_parent_indices]
    child_aligned_costs = action_costs_2d

    err_child = jnp.abs(raw_move_costs[:, jnp.newaxis] - (parent_move_costs + child_aligned_costs))
    err_parent = jnp.abs(
        raw_move_costs[:, jnp.newaxis] - (parent_move_costs + parent_aligned_costs)
    )

    valid_parent_f = valid_parent.astype(raw_move_costs.dtype)[:, jnp.newaxis]
    denom = jnp.maximum(jnp.sum(valid_parent_f), 1.0)
    mean_err_child = jnp.sum(err_child * valid_parent_f) / denom
    mean_err_parent = jnp.sum(err_parent * valid_parent_f) / denom
    min_mean_err = jnp.minimum(mean_err_child, mean_err_parent)

    use_error_based = min_mean_err < 1e-3
    use_parent_indexed_costs = jax.lax.select(
        use_error_based,
        mean_err_parent < mean_err_child,
        default_use_parent_indexed_costs,
    )

    edge_costs = jax.lax.cond(
        use_parent_indexed_costs,
        lambda: padded_action_costs[safe_parent_indices],
        lambda: action_costs_2d,
    )
    return edge_costs.squeeze(1) if is_1d else edge_costs


def build_trajectory_consistency_edges(
    parent_indices: chex.Array,
    action_costs: chex.Array,
    raw_move_costs: chex.Array,
) -> tuple[chex.Array, chex.Array]:
    """Build per-row forward edge cost and adjacent-parent indicator for paired consistency."""
    flat_parents = jnp.asarray(parent_indices).reshape((-1,))
    flat_action_costs = jnp.asarray(action_costs).reshape((-1,))
    flat_move_costs = jnp.asarray(raw_move_costs).reshape((-1,))
    edge_cost = resolve_trajectory_edge_costs(
        flat_parents, flat_action_costs, flat_move_costs
    ).astype(jnp.float32)
    row_indices = jnp.arange(flat_parents.shape[0], dtype=flat_parents.dtype)
    edge_is_prev = (flat_parents >= 0) & (flat_parents == (row_indices - 1))
    return edge_cost, edge_is_prev


def compute_diffusion_targets(
    initial_values: chex.Array,  # [N] or [N, D]
    is_solved: chex.Array,  # [N]
    parent_indices: chex.Array,  # [N]
    action_costs: chex.Array,  # [N] or [N, D]
    raw_move_costs: chex.Array,  # [N]
    k_max: int,
    inverse_indices: chex.Array,  # [N] mapping row to unique group
    num_unique: int,
    inverse_state_indices: chex.Array | None = None,  # [N] mapping row to unique state group
    num_unique_states: int | None = None,
):
    """Compute diffusion targets using Bellman propagation along trajectories.

    This unifies the logic for state-based (heuristic) and state-action-based (Q) diffusion.
    """
    initial_values = jnp.asarray(initial_values)
    is_solved = jnp.asarray(is_solved)
    action_costs = jnp.asarray(action_costs)
    raw_move_costs = jnp.asarray(raw_move_costs)
    dataset_size = initial_values.shape[0]

    # Ensure values are at least 2D [N, D] for consistent handling
    is_1d = initial_values.ndim == 1
    if is_1d:
        initial_values = initial_values[:, jnp.newaxis]
        action_costs = action_costs[:, jnp.newaxis]

    # Always ensure is_solved matches initial_values dimensions for broadcasting
    if is_solved.ndim == 1:
        is_solved = is_solved[:, jnp.newaxis]

    valid_parent = (parent_indices >= 0) & (parent_indices < dataset_size)
    safe_parent_indices = jnp.where(valid_parent, parent_indices, dataset_size)
    edge_costs = resolve_trajectory_edge_costs(parent_indices, action_costs, raw_move_costs)

    def _collapse(vals, inv_idx, n_unique):
        return jnp.full((n_unique, vals.shape[1]), jnp.inf, dtype=vals.dtype).at[inv_idx].min(vals)

    def body_fun(_, v):
        # v is padded [N+1, D]
        unique_v = _collapse(v[:dataset_size], inverse_indices, num_unique)
        current_v = unique_v[inverse_indices]

        if inverse_state_indices is not None and num_unique_states is not None:
            # Q-learning: propagate V(s') = min over all rows at the parent's state.
            # The trajectory parent's own row is a member of that state group, so its
            # value is always >= the group min; no separate parent-row lookup needed.
            state_min_v = _collapse(current_v, inverse_state_indices, num_unique_states)
            padded_state_min_v = jnp.pad(state_min_v, ((0, 1), (0, 0)), constant_values=jnp.inf)

            inverse_state_indices_padded = jnp.pad(
                inverse_state_indices, (0, 1), constant_values=num_unique_states
            )
            parent_state_group = inverse_state_indices_padded[safe_parent_indices]
            v_parents = padded_state_min_v[parent_state_group]
        else:
            # Heuristic: simple propagation
            collapsed_padded_v = jnp.pad(current_v, ((0, 1), (0, 0)), constant_values=jnp.inf)
            v_parents = collapsed_padded_v[safe_parent_indices]

        new_v = edge_costs + v_parents
        improved_v = jnp.minimum(current_v, new_v)

        # [Goal State Anchoring]
        improved_v = jnp.where(is_solved, 0.0, improved_v)

        # [Utilizing State Identity]
        # Consolidate improvements across identical states immediately
        unique_improved = _collapse(improved_v, inverse_indices, num_unique)
        improved_v = unique_improved[inverse_indices]

        return v.at[:dataset_size].set(improved_v)

    padded_v = jnp.pad(initial_values, ((0, 1), (0, 0)), constant_values=jnp.inf)
    final_padded_v = jax.lax.fori_loop(0, k_max, body_fun, padded_v)

    result = _collapse(final_padded_v[:dataset_size], inverse_indices, num_unique)[inverse_indices]

    if is_1d:
        result = result.squeeze(1)
    return result


def wrap_dataset_runner(
    dataset_size: int,
    steps: int,
    jited_create_shuffled_path: Callable,
    base_get_datasets: Callable,
    diffusion_get_datasets: Callable,
    should_use_diffusion_fn: Callable[[int], bool],
    n_devices: int = 1,
):
    """Wrap dataset extraction into a runner that handles pmap and diffusion warmup.

    The returned function accepts a TrainStateExtended object and extracts:
    - target_params from state.target_params and state.target_batch_stats
    - eval_params from state.params (with batch_stats if present)
    """
    from train_util.optimizer import get_eval_params
    from train_util.train_state import TrainStateExtended

    def _extract_params_from_state(state: TrainStateExtended) -> tuple[dict, dict]:
        """Extract target_params and eval_params from TrainStateExtended."""
        target_params = {"params": state.target_params}
        eval_params = {"params": get_eval_params(state.opt_state, state.params)}

        if state.target_batch_stats is not None:
            target_params["batch_stats"] = state.target_batch_stats
        if state.batch_stats is not None:
            eval_params["batch_stats"] = state.batch_stats
        return target_params, eval_params

    def build_default_runner():
        @jax.jit
        def runner(
            target_params: Any,
            params: Any,
            key: chex.PRNGKey,
            backup_temperature: jax.Array,
        ):
            def scan_fn(scan_key, _):
                scan_key, subkey = jax.random.split(scan_key)
                paths = jited_create_shuffled_path(subkey)
                return scan_key, paths

            key_inner, paths = jax.lax.scan(scan_fn, key, None, length=steps)
            paths = flatten_scanned_paths(paths, dataset_size)
            return base_get_datasets(
                target_params,
                params,
                paths,
                key_inner,
                backup_temperature=backup_temperature,
            )

        return runner

    def build_diffusion_runner():
        @jax.jit
        def runner(target_params: Any, params: Any, key: chex.PRNGKey):
            def scan_fn(scan_key, _):
                scan_key, subkey = jax.random.split(scan_key)
                paths = jited_create_shuffled_path(subkey)
                return scan_key, paths

            key_inner, paths = jax.lax.scan(scan_fn, key, None, length=steps)
            paths = flatten_scanned_paths(paths, dataset_size)
            return diffusion_get_datasets(target_params, params, paths, key_inner)

        return runner

    default_runner = build_default_runner()
    diffusion_runner = build_diffusion_runner()

    if n_devices > 1:
        pmap_default_runner = jax.pmap(default_runner, in_axes=(None, None, 0, None))
        pmap_diffusion_runner = jax.pmap(diffusion_runner, in_axes=(None, None, 0))

        def get_datasets(
            state: TrainStateExtended,
            key: chex.PRNGKey,
            step: int,
            *,
            backup_temperature: float = 0.0,
        ):
            target_params, eval_params = _extract_params_from_state(state)
            keys = jax.random.split(key, n_devices)
            if should_use_diffusion_fn(step):
                return pmap_diffusion_runner(target_params, eval_params, keys)
            return pmap_default_runner(
                target_params,
                eval_params,
                keys,
                jnp.asarray(backup_temperature, dtype=jnp.float32),
            )

        return get_datasets

    def single_device_get_datasets(
        state: TrainStateExtended,
        key: chex.PRNGKey,
        step: int,
        *,
        backup_temperature: float = 0.0,
    ):
        target_params, eval_params = _extract_params_from_state(state)
        if should_use_diffusion_fn(step):
            return diffusion_runner(target_params, eval_params, key)
        return default_runner(
            target_params,
            eval_params,
            key,
            jnp.asarray(backup_temperature, dtype=jnp.float32),
        )

    return single_device_get_datasets


def _offset_parent_indices_for_scan(parent_indices: chex.Array) -> chex.Array:
    """Offset local `parent_indices` when multiple trajectory chunks are concatenated.

    The various `create_*_shuffled_path` functions return `parent_indices` that are local to a
    single chunk: indices are in `[0, chunk_size)` (or `-1` for invalid), where
    `chunk_size == k_max * shuffle_parallel`.

    In dataset builders, we often generate multiple chunks via `jax.lax.scan`, producing an array
    shaped `[steps, chunk_size]`. When these are flattened, each chunk must have its parent indices
    shifted by `step_idx * chunk_size` so pointers remain within the correct chunk.
    """
    if parent_indices.ndim != 2:
        return parent_indices
    steps, chunk_size = parent_indices.shape
    offsets = (jnp.arange(steps, dtype=parent_indices.dtype) * chunk_size)[:, jnp.newaxis]
    return jnp.where(parent_indices >= 0, parent_indices + offsets, parent_indices)


def flatten_scanned_paths(paths: dict[str, chex.Array], dataset_size: int) -> dict[str, chex.Array]:
    """Flatten `jax.lax.scan` outputs of shuffled paths into a dataset batch.

    Handles `parent_indices` specially: when multiple chunks are concatenated, parent pointers are
    offset so they continue to reference the correct row after flattening.
    """
    dataset_size = int(dataset_size)
    out = dict(paths)
    if "parent_indices" in out:
        out["parent_indices"] = _offset_parent_indices_for_scan(out["parent_indices"])
    for k, v in out.items():
        out[k] = v.flatten()[:dataset_size]
    return out
