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
):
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
    nn_minibatch_size = min(dataset_size, max_batch_size)
    while dataset_size % nn_minibatch_size:
        # Any smaller divisor needs at least this many batches. Skip widths
        # too large to fit that count instead of trying each batch count.
        n_batches = dataset_size // nn_minibatch_size + 1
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


def _tree_to_uint32_rows(key_tree: Any, total: int) -> jax.Array:
    """Flatten every leaf of ``key_tree`` into a ``(total, K)`` ``uint32`` matrix."""
    leaves = jax.tree_util.tree_leaves(key_tree, is_leaf=lambda x: isinstance(x, Xtructurable))
    blocks: list[jax.Array] = []
    for leaf in leaves:
        if isinstance(leaf, Xtructurable):
            cols = leaf.uint32ed.reshape(total, -1)
        else:
            arr = jnp.asarray(leaf)
            if arr.dtype == jnp.uint32:
                cols = arr.reshape(total, -1)
            elif arr.dtype == jnp.int32:
                cols = jax.lax.bitcast_convert_type(arr, jnp.uint32).reshape(total, -1)
            elif arr.dtype == jnp.float32:
                normalized = jnp.where(arr == 0, jnp.float32(0.0), arr)
                cols = jax.lax.bitcast_convert_type(normalized, jnp.uint32).reshape(total, -1)
            elif arr.dtype == jnp.bool_ or (
                jnp.issubdtype(arr.dtype, jnp.integer) and arr.dtype.itemsize < 4
            ):
                cols = arr.astype(jnp.uint32).reshape(total, -1)
            elif arr.dtype in (jnp.int64, jnp.uint64, jnp.float64):
                normalized = (
                    jnp.where(arr == 0, jnp.float64(0.0), arr) if arr.dtype == jnp.float64 else arr
                )
                u64 = jax.lax.bitcast_convert_type(normalized, jnp.uint64).reshape(total, -1)
                lo = jnp.bitwise_and(u64, jnp.uint64(0xFFFFFFFF)).astype(jnp.uint32)
                hi = jnp.right_shift(u64, jnp.uint64(32)).astype(jnp.uint32)
                cols = jnp.concatenate([lo, hi], axis=1)
            else:
                raise TypeError(f"Unsupported key leaf dtype for deduplication: {arr.dtype}")
        if cols.shape[1] > 0:
            blocks.append(cols)
    if not blocks:
        return jnp.zeros((total, 0), dtype=jnp.uint32)
    return jnp.concatenate(blocks, axis=1)


def deduplicate_key_tree(
    key_tree: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return collision-free ``(mask, indices, inverse, count)`` for a PyTree key batch.

    Uses ``xnp.unique_mask`` as an O(N log N) hash pre-filter and splits only hash-colliding
    groups via single-column lexsort passes until every leaf bit matches its representative.
    """
    leaves = jax.tree_util.tree_leaves(key_tree, is_leaf=lambda x: isinstance(x, Xtructurable))
    if not leaves:
        raise ValueError("key_tree must contain at least one batched leaf")
    if leaves[0].ndim < 1:
        raise ValueError("key_tree leaves must be batched (ndim >= 1)")
    total = int(leaves[0].shape[0])
    for leaf in leaves[1:]:
        if leaf.ndim < 1 or int(leaf.shape[0]) != total:
            raise ValueError(
                f"Every key_tree leaf must share leading batch axis {total}, got {leaf.shape}"
            )
    if total == 0:
        empty_bool = jnp.zeros((0,), dtype=jnp.bool_)
        empty_idx = jnp.zeros((0,), dtype=jnp.int32)
        return empty_bool, empty_idx, empty_idx, jnp.int32(0)

    keys = _tree_to_uint32_rows(key_tree, total)
    if keys.shape[1] == 0:
        mask = jnp.zeros((total,), dtype=jnp.bool_).at[0].set(True)
        indices = jnp.full((total,), total, dtype=jnp.int32).at[0].set(0)
        inverse = jnp.zeros((total,), dtype=jnp.int32)
        return mask, indices, inverse, jnp.int32(1)

    mask, indices, inverse = xnp.unique_mask(
        keys,
        key_fn=lambda row: row,
        batch_len=total,
        return_index=True,
        return_inverse=True,
    )
    count = jnp.sum(mask, dtype=jnp.int32)
    identity = jnp.arange(total, dtype=jnp.int32)

    def _col_mismatch(group_id: jax.Array, rep_indices: jax.Array) -> jax.Array:
        reps = rep_indices[jnp.clip(group_id, 0, total - 1)]
        safe_reps = jnp.clip(reps, 0, total - 1)
        return jnp.any(keys != keys[safe_reps], axis=0)

    def _cond(state: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        group_id, rep_indices, _, _ = state
        return jnp.any(_col_mismatch(group_id, rep_indices))

    def _body(
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        group_id, rep_indices, _, _ = state
        col = jnp.argmax(_col_mismatch(group_id, rep_indices))
        col_vals = keys[:, col]
        perm = jnp.lexsort((col_vals, group_id))
        sorted_g = group_id[perm]
        sorted_c = col_vals[perm]
        is_diff = (sorted_g[1:] != sorted_g[:-1]) | (sorted_c[1:] != sorted_c[:-1])
        run_start = jnp.concatenate([jnp.array([True]), is_diff])
        new_g_sorted = jnp.cumsum(run_start.astype(jnp.int32)) - 1
        new_group_id = jnp.zeros((total,), dtype=jnp.int32).at[perm].set(new_g_sorted)
        new_count = jnp.sum(run_start, dtype=jnp.int32)
        new_rep_indices = jnp.full((total,), total, dtype=jnp.int32).at[new_g_sorted].min(perm)
        new_mask = identity == new_rep_indices[new_group_id]
        return new_group_id, new_rep_indices, new_count, new_mask

    inverse, indices, count, mask = jax.lax.while_loop(
        _cond, _body, (inverse, indices, count, mask)
    )
    return mask, indices, inverse, count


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
    valid_rows: chex.Array | None = None,  # [N] optional mask excluding invalid transitions
):
    """Compute diffusion targets using Bellman propagation along trajectories.

    This unifies the logic for state-based (heuristic) and state-action-based (Q) diffusion.
    When ``inverse_state_indices`` is provided, ``inverse_indices`` must refine it (every
    unique state-action group belongs to a single unique state group).
    """
    initial_values = jnp.asarray(initial_values)
    is_solved = jnp.asarray(is_solved, dtype=jnp.bool_)
    parent_indices = jnp.asarray(parent_indices)
    action_costs = jnp.asarray(action_costs)
    raw_move_costs = jnp.asarray(raw_move_costs)
    inverse_indices = jnp.asarray(inverse_indices)
    dataset_size = initial_values.shape[0]

    # Ensure values are at least 2D [N, D] for consistent handling.
    is_1d = initial_values.ndim == 1
    if is_1d:
        initial_values = initial_values[:, jnp.newaxis]
        action_costs = action_costs[:, jnp.newaxis]

    if is_solved.ndim == 1:
        is_solved = is_solved[:, jnp.newaxis]

    # Edge cost alignment logic.
    idx = jnp.arange(dataset_size, dtype=parent_indices.dtype)
    valid_parent = (parent_indices >= 0) & (parent_indices < dataset_size)
    valid_rows_1d = (
        None
        if valid_rows is None
        else jnp.asarray(valid_rows, dtype=jnp.bool_).reshape((dataset_size,))
    )
    if valid_rows_1d is not None:
        valid_parent = valid_parent & valid_rows_1d
    valid_parent_2d = valid_parent[:, jnp.newaxis]
    safe_parent_row = jnp.where(valid_parent, parent_indices, 0)

    behind_ratio = jnp.sum((safe_parent_row < idx) & valid_parent).astype(
        jnp.float32
    ) / jnp.maximum(jnp.sum(valid_parent).astype(jnp.float32), 1.0)

    parent_move_costs = jnp.where(
        valid_parent,
        raw_move_costs[safe_parent_row],
        jnp.asarray(0.0, dtype=raw_move_costs.dtype),
    )
    if parent_move_costs.ndim == 1:
        parent_move_costs = parent_move_costs[:, jnp.newaxis]

    parent_aligned_costs = jnp.where(
        valid_parent_2d,
        action_costs[safe_parent_row],
        jnp.asarray(0.0, dtype=action_costs.dtype),
    )

    err_child = jnp.abs(raw_move_costs[:, jnp.newaxis] - (parent_move_costs + action_costs))
    err_parent = jnp.abs(
        raw_move_costs[:, jnp.newaxis] - (parent_move_costs + parent_aligned_costs)
    )

    valid_parent_f = valid_parent.astype(raw_move_costs.dtype)[:, jnp.newaxis]
    denom = jnp.maximum(jnp.sum(valid_parent_f), 1.0)
    mean_err_child = jnp.sum(err_child * valid_parent_f) / denom
    mean_err_parent = jnp.sum(err_parent * valid_parent_f) / denom

    use_parent_indexed_costs = jax.lax.select(
        jnp.minimum(mean_err_child, mean_err_parent) < 1e-3,
        mean_err_parent < mean_err_child,
        behind_ratio > 0.5,
    )

    edge_costs = jax.lax.cond(
        use_parent_indexed_costs,
        lambda: parent_aligned_costs,
        lambda: action_costs,
    )

    dtype = initial_values.dtype
    value_dim = initial_values.shape[1]
    inf_val = jnp.asarray(jnp.inf, dtype=dtype)
    zero_val = jnp.asarray(0.0, dtype=dtype)
    edge_costs = edge_costs.astype(dtype)
    if valid_rows_1d is not None:
        initial_values = jnp.where(valid_rows_1d[:, jnp.newaxis], initial_values, inf_val)

    unique_v0 = (
        jnp.full((num_unique, value_dim), inf_val, dtype=dtype)
        .at[inverse_indices]
        .min(initial_values)
    )
    # Goal anchoring stays inside the loop so k_max == 0 returns the unanchored
    # initial collapse and iteration 0 propagates from initial_values before anchoring.
    unique_is_solved = (
        jnp.zeros((num_unique, is_solved.shape[1]), dtype=jnp.bool_)
        .at[inverse_indices]
        .max(is_solved)
    )

    if inverse_state_indices is not None and num_unique_states is not None:
        state_idx_arr = jnp.asarray(inverse_state_indices)
        state_idx_dtype = jnp.int32 if state_idx_arr.dtype.itemsize < 4 else state_idx_arr.dtype
        state_idx_arr = state_idx_arr.astype(state_idx_dtype)
        parent_state_group = state_idx_arr[safe_parent_row]
        # Each active (solve_config, state, action) group maps to one (solve_config, state)
        # group; inactive group slots keep the out-of-bounds sentinel and drop on scatter.
        sa_to_state = (
            jnp.full((num_unique,), num_unique_states, dtype=state_idx_dtype)
            .at[inverse_indices]
            .set(state_idx_arr)
        )

        def get_parent_values(unique_v: jax.Array) -> jax.Array:
            # Propagate V(s') = min_a Q(s', a) directly from unique (s, a) groups without
            # gathering full N-row values first.
            state_min_v = (
                jnp.full((num_unique_states, value_dim), inf_val, dtype=dtype)
                .at[sa_to_state]
                .min(unique_v, mode="drop")
            )
            return jnp.where(valid_parent_2d, state_min_v[parent_state_group], inf_val)
    else:
        parent_unique_idx = inverse_indices[safe_parent_row]

        def get_parent_values(unique_v: jax.Array) -> jax.Array:
            return jnp.where(valid_parent_2d, unique_v[parent_unique_idx], inf_val)

    def cond_fun(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        iter_idx, _, changed = carry
        return (iter_idx < k_max) & changed

    def body_fun(
        carry: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        iter_idx, unique_v, _ = carry
        new_v = edge_costs + get_parent_values(unique_v)
        next_unique_v = unique_v.at[inverse_indices].min(new_v)
        next_unique_v = jnp.where(unique_is_solved, zero_val, next_unique_v)
        changed = jnp.any(next_unique_v != unique_v)
        return iter_idx + 1, next_unique_v, changed

    _, final_unique_v, _ = jax.lax.while_loop(
        cond_fun,
        body_fun,
        (jnp.int32(0), unique_v0, jnp.bool_(True)),
    )

    result = final_unique_v[inverse_indices]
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

    def build_runner(dataset_extractor: Callable):
        @jax.jit
        def runner(target_params: Any, params: Any, key: chex.PRNGKey):
            def scan_fn(scan_key, _):
                scan_key, subkey = jax.random.split(scan_key)
                paths = jited_create_shuffled_path(subkey)
                return scan_key, paths

            key_inner, paths = jax.lax.scan(scan_fn, key, None, length=steps)
            paths = flatten_scanned_paths(paths, dataset_size)
            flatten_dataset = dataset_extractor(target_params, params, paths, key_inner)
            return flatten_dataset

        return runner

    default_runner = build_runner(base_get_datasets)
    diffusion_runner = build_runner(diffusion_get_datasets)

    if n_devices > 1:
        pmap_default_runner = jax.pmap(default_runner, in_axes=(None, None, 0))
        pmap_diffusion_runner = jax.pmap(diffusion_runner, in_axes=(None, None, 0))

        def get_datasets(state: TrainStateExtended, key: chex.PRNGKey, step: int):
            target_params, eval_params = _extract_params_from_state(state)
            keys = jax.random.split(key, n_devices)
            runner = pmap_diffusion_runner if should_use_diffusion_fn(step) else pmap_default_runner
            return runner(target_params, eval_params, keys)

        return get_datasets

    def single_device_get_datasets(state: TrainStateExtended, key: chex.PRNGKey, step: int):
        target_params, eval_params = _extract_params_from_state(state)
        runner = diffusion_runner if should_use_diffusion_fn(step) else default_runner
        return runner(target_params, eval_params, key)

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
