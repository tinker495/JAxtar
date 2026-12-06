"""
Shared core of the A*, A*-D and Q* searches.

Holds the queue value types, the search result buffers and host-side readers that
both expansion families use, and the priority-queue helpers whose semantics must
stay identical across them. The eager family (A*) lives in `search_base_eager.py`; the
deferred family (A*-D, Q*) lives in `search_base_deferred.py`.
"""

import math
from dataclasses import replace
from functools import partial
from typing import Annotated, Callable, TypeVar

import jax
import jax.numpy as jnp
from puxle import Puzzle
from xtructure import (
    BGPQ,
    FieldDescriptor,
    HashIdx,
    HashTable,
    Xtructurable,
    base_dataclass,
)
from xtructure.numpy import where as xnp_where

from JAxtar.annotate import (
    ACTION_DTYPE,
    CUCKOO_TABLE_N,
    HASH_SIZE_MULTIPLIER,
    KEY_DTYPE,
)
from JAxtar.expansion_trace import ExpansionTrace
from JAxtar.solution_trace import (
    SolutionTrace,
    action_pad_int,
)
from JAxtar.utils.array_ops import stable_partition_three

POP_BATCH_FILLED_RATIO = 0.99  # ratio of batch to be filled before popping

SearchResultT = TypeVar("SearchResultT", bound="SearchResult")
TreeT = TypeVar("TreeT")

# Fields every search result keeps as static pytree metadata; families may add more.
SEARCH_RESULT_STATIC_FIELDS = ("action_size", "fixed_batch_pop")


def reinsert_refill_overflow(
    queue: BGPQ, keys: jax.Array, values: Xtructurable, delete_calls: jax.Array
) -> BGPQ:
    """Only a refill can produce overflow entries from the merged batches."""
    refilled = delete_calls > 1
    # The stable merge puts the initial all-inf row before equal buffer padding.
    # Preserve its default payload in those slots when bypassing the heap walk.
    pad = ~refilled & jnp.isposinf(queue.key_buffer)
    queue = queue.replace(val_buffer=xnp_where(pad, values[:-1], queue.val_buffer))
    return jax.lax.fori_loop(
        0, refilled.astype(jnp.int32), lambda _, q: q.insert_sorted(keys, values), queue
    )


def resolve_min_pop(base_min_pop: int, expansion_margin: float) -> int:
    """Keep exact minimum-score expansion unpolluted when ``expansion_margin == 0``."""
    return 1 if float(expansion_margin) == 0.0 else base_min_pop


def select_best_solved_idx(current: "Current", solved: jax.Array) -> "Current":
    """Return the solved candidate in the batch with minimum path cost (g-value)."""
    solved_costs = jnp.where(solved, current.cost, jnp.inf)
    return current[jnp.argmin(solved_costs)]


def should_continue_queue_refill(
    search_result: "SearchResult",
    queue: BGPQ,
    key: jax.Array,
    *,
    limit_by_focal_bound: bool,
    allow_wave_advance: jax.Array,
    remaining_cap: jax.Array,
) -> jax.Array:
    """Return whether a queue refill loop should pop another block before selection."""
    pq_not_empty = queue.size > 0
    filled = jnp.isfinite(key)
    not_full_enough = jnp.mean(filled) < POP_BATCH_FILLED_RATIO
    if not limit_by_focal_bound:
        return jnp.logical_and(pq_not_empty, not_full_enough)

    valid_count = jnp.sum(filled, dtype=jnp.int32)
    cur_min = jnp.min(jnp.where(filled, key, jnp.inf)).astype(jnp.float32)
    has_live = jnp.isfinite(cur_min)
    can_advance = jnp.logical_and(
        allow_wave_advance,
        jnp.logical_and(has_live, cur_min > search_result.focal_bound + 1e-6),
    )
    eff_bound = jnp.where(
        can_advance,
        cur_min + search_result.expansion_margin.astype(jnp.float32),
        search_result.focal_bound,
    )
    pq_min = queue.min_key.astype(jnp.float32)
    # When opening a new wave (FOCAL empty), keep popping past all-stale blocks until at
    # least one live entry sets eff_bound; otherwise refill strictly within eff_bound so
    # next-wave blocks are never popped and immediately reinserted.
    need_live = jnp.logical_and(allow_wave_advance, ~has_live)
    need_more = jnp.logical_or(
        need_live,
        jnp.logical_and(valid_count < remaining_cap, pq_min <= eff_bound + 1e-6),
    )
    return jnp.logical_and(pq_not_empty, jnp.logical_and(not_full_enough, need_more))


def should_promote_from_open(
    search_result: "SearchResult", focal_filled: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return ``(focal_count, need_promote)`` for the FOCAL -> OPEN promotion check."""
    focal_count = jnp.sum(focal_filled, dtype=jnp.int32)
    focal_not_full = jnp.mean(focal_filled) < POP_BATCH_FILLED_RATIO
    # Keep wave integrity: advance to a new wave only when FOCAL is completely
    # empty; when FOCAL has room left in the batch, top up from OPEN only within
    # the same active wave (f <= focal_bound).
    same_wave_avail = (
        search_result.priority_queue.min_key.astype(jnp.float32) <= search_result.focal_bound + 1e-6
    )
    need_promote = jnp.logical_and(
        search_result.priority_queue.size > 0,
        jnp.logical_or(
            focal_count == 0,
            jnp.logical_and(focal_not_full, same_wave_avail),
        ),
    )
    return focal_count, need_promote


def select_open_promotion(
    open_q: BGPQ,
    o_key: jax.Array,
    o_val: Xtructurable,
    *,
    cur_bound: jax.Array,
    expansion_margin: jax.Array,
    focal_count: jax.Array,
    rem_cap: jax.Array,
) -> tuple[BGPQ, jax.Array, jax.Array]:
    """Advance ``focal_bound`` when starting a wave, promote active entries, and reinsert rest."""
    o_filled = jnp.isfinite(o_key)
    open_min = jnp.min(jnp.where(o_filled, o_key, jnp.inf)).astype(jnp.float32)
    has_live = jnp.isfinite(open_min)
    can_advance_wave = jnp.logical_and(focal_count == 0, open_min > cur_bound + 1e-6)
    next_bound = jnp.where(
        jnp.logical_and(has_live, can_advance_wave),
        open_min + expansion_margin.astype(jnp.float32),
        cur_bound,
    )
    o_rank = jnp.cumsum(o_filled, dtype=jnp.int32)
    # Enforce f <= next_bound strictly (open_min <= next_bound guarantees >= 1 entry when
    # live) so admissible heuristics always satisfy C <= C* + expansion_margin.
    o_within = jnp.less_equal(o_key.astype(jnp.float32), next_bound + 1e-6)
    promoted = o_filled & o_within & (o_rank <= rem_cap)
    rejected = o_filled & ~promoted
    open_q = open_q.insert_sorted_masked(o_key, o_val, rejected)
    return open_q, next_bound, promoted


def merge_masked_batches(
    first_mask: jax.Array,
    first_tree: TreeT,
    second_mask: jax.Array,
    second_tree: TreeT,
    default_tree: TreeT,
) -> tuple[TreeT, jax.Array]:
    """Pack active entries of ``first_tree`` followed by ``second_tree`` into one batch.

    Requires ``sum(first_mask) + sum(second_mask) <= B``; callers cap ``second_mask``
    to ``B - sum(first_mask)``. Returns a contiguous prefix-packed ``(tree, mask)``.
    """
    n = first_mask.shape[0]
    lanes = jnp.arange(n, dtype=jnp.int32)
    first_count = jnp.sum(first_mask, dtype=jnp.int32)
    second_count = jnp.sum(second_mask, dtype=jnp.int32)
    first_dest = jnp.cumsum(first_mask, dtype=jnp.int32) - 1
    second_dest = first_count + jnp.cumsum(second_mask, dtype=jnp.int32) - 1
    first_idx = jnp.where(first_mask, first_dest, n + lanes)
    second_idx = jnp.where(second_mask, second_dest, n + lanes)

    def _merge_leaf(default_leaf, first_leaf, second_leaf):
        out = default_leaf.at[first_idx].set(first_leaf, mode="drop", unique_indices=True)
        return out.at[second_idx].set(second_leaf, mode="drop", unique_indices=True)

    merged_tree = jax.tree_util.tree_map(_merge_leaf, default_tree, first_tree, second_tree)
    merged_mask = lanes < (first_count + second_count)
    return merged_tree, merged_mask


def insert_priority_queue_batches(
    search_result: SearchResultT,
    keys,
    vals,
    masks: jax.Array,
    *,
    presorted: bool = False,
    prefix_rows: bool = False,
) -> SearchResultT:
    """Insert action-major candidate batches into the priority queue.

    Shared by both expansion families (single and bidirectional) to keep
    insertion semantics identical before the family's pop.
    ``presorted`` skips BGPQ's per-row sort when the flattened candidate set
    was already sorted before being split into rows.
    ``prefix_rows`` is the caller's promise that the selected entries occupy a
    prefix of the flattened batch (eager A* partitions candidates that way, Q*
    sorts them globally), so the rows with work are the first
    ``ceil(count / row_width)``. They go through BGPQ's multi-row insert, which
    sinks all rows in one batched wavefront instead of one full insert per row.
    """

    def _insert(sr: SearchResultT, key_row, val_row):
        insert = sr.priority_queue.insert_sorted if presorted else sr.priority_queue.insert
        sr.priority_queue = insert(key_row, val_row)
        return sr

    def _scan(sr: SearchResultT, row):
        key_row, val_row, mask_row = row
        sr = jax.lax.cond(
            jnp.any(mask_row),
            _insert,
            lambda current_sr, *args: current_sr,
            sr,
            key_row,
            val_row,
        )
        return sr, None

    if prefix_rows:
        row_width = keys.shape[1]
        n_rows = (jnp.sum(masks, dtype=jnp.int32) + row_width - 1) // row_width
        pq = search_result.priority_queue
        insert_rows = pq.insert_sorted_rows if presorted else pq.insert_rows
        search_result.priority_queue = insert_rows(keys, vals, n_rows)
    else:
        search_result, _ = jax.lax.scan(_scan, search_result, (keys, vals, masks))

    def _update_pq_insert(sr: SearchResultT):
        row_any = jnp.any(masks, axis=1)
        return replace(
            sr,
            xtr_pq_insert_calls=sr.xtr_pq_insert_calls + jnp.sum(row_any).astype(jnp.int32),
            xtr_pq_insert_items=sr.xtr_pq_insert_items + jnp.sum(masks).astype(jnp.int32),
        )

    search_result = jax.lax.cond(
        search_result.xtr_enabled,
        _update_pq_insert,
        lambda sr: sr,
        search_result,
    )
    return search_result


def _insert_masked_partition(
    pq: BGPQ,
    flat_keys: jax.Array,
    flat_vals: Xtructurable,
    flat_mask: jax.Array,
    action_size: int,
    row_width: int,
) -> tuple[BGPQ, jax.Array, jax.Array]:
    """Pack active entries to prefix rows in O(A*B) and insert into a BGPQ."""
    n_items = jnp.sum(flat_mask, dtype=jnp.int32)
    n_rows = (n_items + row_width - 1) // row_width
    perm = stable_partition_three(flat_mask, jnp.zeros_like(flat_mask, dtype=jnp.bool_))
    packed_keys = jnp.where(flat_mask, flat_keys, jnp.inf)[perm].reshape(action_size, row_width)
    packed_vals = flat_vals[perm].reshape((action_size, row_width))
    pq = pq.insert_rows(packed_keys, packed_vals, n_rows)
    return pq, n_rows, n_items


def insert_focal_batches(
    search_result: SearchResultT,
    guidance_keys: jax.Array,
    unweighted_keys: jax.Array,
    vals: Xtructurable,
    masks: jax.Array,
    *,
    presorted: bool = False,
    prefix_rows: bool = False,
) -> SearchResultT:
    """Insert candidates into the single PQ (fixed batch) or disjoint OPEN/FOCAL heaps.

    When ``fixed_batch_pop`` is True (``expansion_margin = inf``), forwards directly to
    ``insert_priority_queue_batches`` on the single priority queue with zero overhead.
    When ``fixed_batch_pop`` is False, candidates are disjointly partitioned by their
    unweighted score ``f = g + h`` against ``search_result.focal_bound``:
    - ``f <= focal_bound`` enters ``focal_queue`` keyed by ``guidance_keys`` (``w*g + h``).
    - ``f > focal_bound`` enters ``priority_queue`` (OPEN) keyed by ``unweighted_keys``.
    """
    if search_result.fixed_batch_pop:
        return insert_priority_queue_batches(
            search_result,
            guidance_keys,
            vals,
            masks,
            presorted=presorted,
            prefix_rows=prefix_rows,
        )

    assert search_result.focal_queue is not None
    action_size, row_width = unweighted_keys.shape
    flat_unweighted = unweighted_keys.reshape(-1)
    flat_guidance = guidance_keys.reshape(-1)
    flat_vals = vals.flatten()
    flat_masks = masks.reshape(-1)

    unweighted_f32 = flat_unweighted.astype(jnp.float32)
    # Keep focal_bound monotone per wave: when Wave k opened from OPEN with FOCAL empty,
    # open_min <= C* already held unconditionally for any admissible heuristic (consistent
    # or not), so focal_bound = open_min + expansion_margin <= C* + expansion_margin stays
    # valid for the entire wave. Tightening downward mid-wave on a single noisy child would
    # collapse the wave under neural heuristics and thrash OPEN with tiny batches.
    bound = search_result.focal_bound

    in_focal = jnp.logical_and(flat_masks, unweighted_f32 <= bound + 1e-6)
    in_open = jnp.logical_and(flat_masks, ~in_focal)

    focal_q, n_focal_rows, n_focal = _insert_masked_partition(
        search_result.focal_queue, flat_guidance, flat_vals, in_focal, action_size, row_width
    )
    open_q, n_open_rows, n_open = _insert_masked_partition(
        search_result.priority_queue, flat_unweighted, flat_vals, in_open, action_size, row_width
    )
    search_result.focal_queue = focal_q
    search_result.priority_queue = open_q

    def _update_focal_insert(sr: SearchResultT):
        return replace(
            sr,
            xtr_pq_insert_calls=sr.xtr_pq_insert_calls + n_focal_rows + n_open_rows,
            xtr_pq_insert_items=sr.xtr_pq_insert_items + n_focal + n_open,
        )

    return jax.lax.cond(
        search_result.xtr_enabled,
        _update_focal_insert,
        lambda sr: sr,
        search_result,
    )


def record_pq_pop(
    search_result: SearchResultT,
    process_mask: jax.Array,
    delete_calls: jax.Array,
    popped_total: jax.Array,
) -> SearchResultT:
    """Add one pop's priority-queue workload counters when the xtr_* counters are enabled."""

    def update(sr: SearchResultT) -> SearchResultT:
        processed = jnp.sum(process_mask).astype(jnp.int32)
        heap_size = sr.priority_queue.heap_size.astype(jnp.int32)
        buffer_size = sr.priority_queue.buffer_size.astype(jnp.int32)
        if sr.focal_queue is not None:
            heap_size = heap_size + sr.focal_queue.heap_size.astype(jnp.int32)
            buffer_size = buffer_size + sr.focal_queue.buffer_size.astype(jnp.int32)
        return replace(
            sr,
            xtr_steps=sr.xtr_steps + jnp.array(1, dtype=jnp.int32),
            xtr_pq_delete_calls=sr.xtr_pq_delete_calls + delete_calls,
            xtr_pq_popped_items=sr.xtr_pq_popped_items + popped_total,
            xtr_pq_processed_items=sr.xtr_pq_processed_items + processed,
            xtr_pq_requeued_items=sr.xtr_pq_requeued_items + (popped_total - processed),
            xtr_pq_heap_size_sum=sr.xtr_pq_heap_size_sum + heap_size,
            xtr_pq_buffer_size_sum=sr.xtr_pq_buffer_size_sum + buffer_size,
            xtr_pq_size_samples=sr.xtr_pq_size_samples + jnp.array(1, dtype=jnp.int32),
        )

    return jax.lax.cond(search_result.xtr_enabled, update, lambda sr: sr, search_result)


def insert_start(search_result: "SearchResult", start: Xtructurable) -> HashIdx:
    """Insert the start state with cost 0 (mutates `search_result`) and return its slot."""
    search_result.hashtable, _, hash_idx = search_result.hashtable.insert(start)
    search_result.cost = search_result.cost.at[hash_idx.index].set(0)
    return hash_idx


def search_continues(
    puzzle: Puzzle,
    search_result: "SearchResult",
    solve_config: Puzzle.SolveConfig,
    states: Xtructurable,
    filled: jax.Array,
) -> jax.Array:
    """Loop condition shared by both families: work remains, room remains, nothing solved."""
    size_cond1 = filled.any()  # queue is not empty
    size_cond2 = search_result.hashtable.size < search_result.capacity  # hash table is not full
    size_cond = jnp.logical_and(size_cond1, size_cond2)

    solved = puzzle.batched_is_solved(solve_config, states)
    solved = jnp.logical_and(solved, filled)
    return jnp.logical_and(size_cond, ~solved.any())


@partial(jax.jit, static_argnames=("max_steps",))
def _reconstruct_path_arrays(
    parent_indices: jax.Array,
    costs: jax.Array,
    dists: jax.Array,
    solved_index: jax.Array,
    max_steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    parent_indices = parent_indices.astype(jnp.int32)
    path_idx = jnp.full((max_steps,), -1, dtype=jnp.int32)
    path_costs = jnp.full((max_steps,), jnp.nan, dtype=costs.dtype)
    path_dists = jnp.full((max_steps,), jnp.nan, dtype=dists.dtype)

    def _cond(carry):
        idx, step, *_ = carry
        return jnp.logical_and(idx >= 0, step < max_steps)

    def _body(carry):
        idx, step, path_idx, path_costs, path_dists = carry
        path_idx = path_idx.at[step].set(idx)
        path_costs = path_costs.at[step].set(costs[idx])
        path_dists = path_dists.at[step].set(dists[idx])
        next_idx = parent_indices[idx]
        return next_idx, step + 1, path_idx, path_costs, path_dists

    init = (
        solved_index.astype(jnp.int32),
        jnp.array(0, dtype=jnp.int32),
        path_idx,
        path_costs,
        path_dists,
    )
    _, length, path_idx, path_costs, path_dists = jax.lax.while_loop(_cond, _body, init)

    def _detect_loop():
        valid_mask = jnp.arange(max_steps) < length
        sentinel_base = jnp.iinfo(jnp.int32).max
        sentinel = sentinel_base - jnp.arange(max_steps, dtype=jnp.int32)
        safe_used = jnp.where(valid_mask, path_idx, sentinel)
        sorted_used = jnp.sort(safe_used)
        return jnp.any(sorted_used[1:] == sorted_used[:-1])

    def _detect_corruption():
        valid_mask = jnp.arange(max_steps) < length
        pair_valid = jnp.logical_and(valid_mask[1:], valid_mask[:-1])
        next_costs = path_costs[1:]
        prev_costs = path_costs[:-1]
        return jnp.any(jnp.logical_and(next_costs > prev_costs, pair_valid))

    loop_detected = jax.lax.cond(length > 1, _detect_loop, lambda: jnp.array(False))
    corruption_detected = jax.lax.cond(length > 1, _detect_corruption, lambda: jnp.array(False))
    return path_idx, path_costs, path_dists, length, loop_detected, corruption_detected


class Parent(Xtructurable):
    hashidx: Annotated[HashIdx, FieldDescriptor.scalar(dtype=HashIdx)]
    action: Annotated[jax.Array, FieldDescriptor.scalar(dtype=ACTION_DTYPE)]


class Current(Xtructurable):
    hashidx: Annotated[HashIdx, FieldDescriptor.scalar(dtype=HashIdx)]
    cost: Annotated[jax.Array, FieldDescriptor.scalar(dtype=KEY_DTYPE)]


@base_dataclass(static_fields=SEARCH_RESULT_STATIC_FIELDS)
class SearchResult:
    """
    Buffers shared by the A*/A*-D/Q* searches; instantiate a family subclass.

    `EagerSearchResult` (search_base_eager.py) queues `Current` states and
    `DeferredSearchResult` (search_base_deferred.py) queues `DeferredEdge`
    values. Both share the hash table, the per-state cost/dist/parent buffers,
    path reconstruction, and the xtr_* workload counters defined here.

    Attributes:
        hashtable (HashTable): Stores all encountered states for efficient lookup
        priority_queue (BGPQ): Priority queue for ordering state expansions
        action_size (int): Number of actions available from each state
        expansion_margin (jax.Array): Additive score slack above the best candidate in a
                batch (in path-cost units). One pop processes candidates scoring up to
                `best_score + expansion_margin`.
        min_pop (int): Minimum number of states to pop from the priority queue
        cost (jax.Array): Cost array tracking path costs to each state (g value)
        dist (jax.Array): Distance array storing calculated heuristic or Q values
        parent (Parent): Array storing parent state indices for path reconstruction
        solved (jax.Array): Boolean flag indicating if a solution has been found
        solved_idx (Current): Index of the solved state in the hash table
    """

    hashtable: HashTable  # hash table
    priority_queue: BGPQ  # priority queue (OPEN: keyed by f = g + h in focal mode, else f_w)
    focal_queue: BGPQ | None  # FOCAL queue (keyed by guidance f_w when expansion_margin < inf)
    focal_bound: jax.Array  # active safety bound f_min + expansion_margin (float32)
    action_size: int  # number of actions available from each state
    expansion_margin: jax.Array  # additive candidate score slack above the best score
    min_pop: int  # minimum number of states to pop from the priority queue
    fixed_batch_pop: bool  # process every valid candidate without a margin limit
    cost: jax.Array  # cost array - g value
    dist: jax.Array  # distance array - calculated heuristic or Q value
    parent: Parent  # parent array
    solved: jax.Array  # solved array
    solved_idx: Current  # solved index
    pop_generation: jax.Array  # records which pop generation a node was expanded in
    pop_count: jax.Array  # counter for pop_full calls
    xtr_enabled: jax.Array  # enables xtr_* workload counters
    xtr_steps: jax.Array
    xtr_cand_total: jax.Array
    xtr_cand_valid: jax.Array
    xtr_cand_unique: jax.Array
    xtr_accept: jax.Array
    xtr_ht_inserted: jax.Array
    xtr_ht_lookup: jax.Array
    xtr_ht_found: jax.Array
    xtr_pq_insert_calls: jax.Array
    xtr_pq_insert_items: jax.Array
    xtr_pq_delete_calls: jax.Array
    xtr_pq_popped_items: jax.Array
    xtr_pq_processed_items: jax.Array
    xtr_pq_requeued_items: jax.Array
    xtr_pq_heap_size_sum: jax.Array
    xtr_pq_buffer_size_sum: jax.Array
    xtr_pq_size_samples: jax.Array

    @staticmethod
    def _build(
        family: Callable[..., SearchResultT],
        queue_value: type[Xtructurable],
        statecls: Puzzle.State,
        batch_size: int,
        max_nodes: int,
        action_size: int,
        expansion_margin: float,
        min_pop: int,
        seed: int,
        emit_workload_signature: bool,
    ) -> SearchResultT:
        """
        Allocates the shared buffers around a priority queue of `queue_value` entries.

        `family` constructs the result from the shared buffers; a family with
        extra required fields binds them before passing its constructor.

        Args:
            family: Constructor of the family's search result
            queue_value: Priority-queue value type of the family
            statecls (Puzzle.State): The state class for the puzzle being solved
            batch_size (int): Size of batches for parallel processing
            max_nodes (int): Maximum number of nodes to store
            action_size (int): Number of actions available from each state
            expansion_margin (float): Additive score slack above the best candidate in a
                batch (in path-cost units). Candidates scoring up to
                `best_score + expansion_margin` are expanded together:
                - `expansion_margin = 0`: Expands only the exact minimum-score tier.
                - `expansion_margin > 0`: Expands candidates within `+expansion_margin`.
                - `expansion_margin = inf`: Fixed-batch expansion without margin filtering.
            min_pop (int): Minimum number of nodes to pop from the priority queue.
            seed (int): Random seed for hash function initialization
            emit_workload_signature (bool): Enables the xtr_* workload counters
        """
        margin_val = float(expansion_margin)
        if math.isnan(margin_val) or margin_val < 0.0:
            raise ValueError(f"expansion_margin must be >= 0 or inf, got {expansion_margin!r}.")
        hashtable: HashTable = HashTable.build(
            statecls, seed, max_nodes, CUCKOO_TABLE_N, HASH_SIZE_MULTIPLIER
        )
        fixed_batch_pop = math.isinf(margin_val)
        priority_queue = BGPQ.build(max_nodes, batch_size, queue_value, KEY_DTYPE)
        focal_queue = (
            None if fixed_batch_pop else BGPQ.build(max_nodes, batch_size, queue_value, KEY_DTYPE)
        )
        # Sentinel -inf starts with no active wave so root children flow into OPEN
        # and initialize Wave 0 from OPEN's exact minimum f-value.
        focal_bound = jnp.asarray(jnp.inf if fixed_batch_pop else -jnp.inf, dtype=jnp.float32)

        # Initialize arrays for tracking costs and state relationships
        # +1 for -1 index as a dummy node
        cost = jnp.full(hashtable.table.shape, jnp.inf, dtype=KEY_DTYPE)
        dist = jnp.full(hashtable.table.shape, jnp.inf, dtype=KEY_DTYPE)
        parent = Parent.default(hashtable.table.shape)
        solved = jnp.array(False)
        solved_idx = Current.default((1,))
        pop_generation = jnp.full(hashtable.table.shape, -1, dtype=jnp.int32)
        pop_count = jnp.array(0, dtype=jnp.int32)
        xtr_enabled = jnp.array(emit_workload_signature, dtype=jnp.bool_)
        xtr_zero = jnp.array(0, dtype=jnp.int32)

        return family(
            hashtable=hashtable,
            priority_queue=priority_queue,
            focal_queue=focal_queue,
            focal_bound=focal_bound,
            action_size=action_size,
            expansion_margin=jnp.asarray(margin_val, dtype=jnp.float32),
            min_pop=min_pop,
            fixed_batch_pop=fixed_batch_pop,
            cost=cost,
            dist=dist,
            parent=parent,
            solved=solved,
            solved_idx=solved_idx,
            pop_generation=pop_generation,
            pop_count=pop_count,
            xtr_enabled=xtr_enabled,
            xtr_steps=jnp.array(0, dtype=jnp.int32),
            xtr_cand_total=xtr_zero,
            xtr_cand_valid=xtr_zero,
            xtr_cand_unique=xtr_zero,
            xtr_accept=xtr_zero,
            xtr_ht_inserted=xtr_zero,
            xtr_ht_lookup=xtr_zero,
            xtr_ht_found=xtr_zero,
            xtr_pq_insert_calls=xtr_zero,
            xtr_pq_insert_items=xtr_zero,
            xtr_pq_delete_calls=xtr_zero,
            xtr_pq_popped_items=xtr_zero,
            xtr_pq_processed_items=xtr_zero,
            xtr_pq_requeued_items=xtr_zero,
            xtr_pq_heap_size_sum=xtr_zero,
            xtr_pq_buffer_size_sum=xtr_zero,
            xtr_pq_size_samples=xtr_zero,
        )

    @property
    def capacity(self) -> int:
        """Maximum number of states that can be stored."""
        return self.hashtable.capacity

    @property
    def batch_size(self) -> int:
        """Batch size of the search."""
        return self.priority_queue.batch_size

    @property
    def generated_size(self) -> jax.Array:
        """Number of states the search generated.

        Eager expansion inserts every child into the hash table, so hash usage is the
        generated count. `DeferredSearchResult` overrides this. Use `hashtable.size`
        directly wherever hash occupancy itself is meant.
        """
        return self.hashtable.size

    @property
    def solved_cost(self) -> jax.Array:
        """Path cost of the solved state; meaningful only when `solved`."""
        return self.cost[self.solved_idx.hashidx.index]

    def _read_solved_path(search_result) -> tuple[list[Parent], jax.Array]:
        """Read forward edges and the reverse-order distances collected during the walk."""
        assert search_result.solved
        solved_idx = search_result.solved_idx
        solved_index = int(jax.device_get(solved_idx.hashidx.index))
        max_steps = max(1, int(jax.device_get(search_result.hashtable.size)) + 1)

        # Most traces fit a small fixed buffer. If the walk fills it, retry with
        # the original full budget to preserve long paths and cycle diagnostics.
        for budget in (min(64, max_steps), max_steps):
            (
                path_idx,
                path_costs,
                path_dists,
                length,
                loop_detected,
                corruption_detected,
            ) = _reconstruct_path_arrays(
                search_result.parent.hashidx.index,
                search_result.cost,
                search_result.dist,
                jnp.array(solved_index, dtype=jnp.int32),
                max_steps=budget,
            )
            path_idx, length = jax.device_get((path_idx, length))
            length = int(length)
            if budget == max_steps:
                break
            if length < budget:
                # The full-budget loop check pads with INT_MAX - lane. Corrupt
                # positive indices may alias those sentinels even on a short walk.
                if length < 2 or int(path_idx[:length].max()) <= (1 << 31) - 1 - max_steps:
                    break
        loop_detected = bool(jax.device_get(loop_detected))
        corruption_detected = bool(jax.device_get(corruption_detected))

        path: list[Parent] = []
        steps_added = 0
        for step in range(max(0, length - 1)):
            parent_idx = int(path_idx[step + 1])
            if parent_idx == -1:
                break
            path.append(search_result.parent[int(path_idx[step])])
            steps_added += 1

        path.reverse()

        loop_idx = int(path_idx[length - 1]) if length > 0 else -1
        if loop_detected:
            print(
                "PATH_RECONSTRUCTION_DIAGNOSTIC | "
                f"loop_detected=True | loop_idx={loop_idx} | "
                "corruption_detected=False"
            )

        # Check that costs are monotonically increasing to prevent path corruption
        if corruption_detected:
            path_costs = jax.device_get(path_costs)
            path_dists = jax.device_get(path_dists)
            used_len = steps_added + 1
            costs = [float(val) for val in path_costs[:used_len]]
            dists = [float(val) for val in path_dists[:used_len]]
            costs.reverse()
            dists.reverse()

            first_drop_idx = next(
                (idx for idx in range(1, len(costs)) if costs[idx] < costs[idx - 1]),
                None,
            )
            drop_details = ""
            if first_drop_idx is not None:
                drop_details = (
                    f" | prev_cost={costs[first_drop_idx - 1]} | next_cost={costs[first_drop_idx]}"
                )
            raise AssertionError(
                "PATH_RECONSTRUCTION_DIAGNOSTIC | "
                f"loop_detected={loop_detected} | "
                f"loop_idx={loop_idx} | "
                "corruption_detected=True | "
                f"first_cost_drop_idx={first_drop_idx}"
                f"{drop_details} | "
                f"costs={costs} | "
                f"dists={dists}"
            )

        if not length:
            # A malformed signed starting index skips the walk. The trace still
            # exposes the solved slot's distance and state in that case.
            path_dists = search_result.get_dist(solved_idx.hashidx).reshape(1)
        return path, path_dists

    def _get_solved_path(search_result) -> list[Parent]:
        """Get the edges from the start to the solved state, in path order."""
        edges, _ = search_result._read_solved_path()
        return edges

    def to_solution_trace(
        search_result,
        *,
        puzzle: Puzzle | None = None,
    ) -> SolutionTrace:
        """Return the host-side solution trace for CLI/evaluation adapters."""
        if not bool(jax.device_get(search_result.solved)):
            return SolutionTrace.unsolved()

        action_pad = action_pad_int(ACTION_DTYPE)
        edges, reverse_dists = search_result._read_solved_path()
        raw_actions = [edge.action for edge in edges]
        path = [edge.hashidx for edge in edges] + [search_result.solved_idx.hashidx]
        states = tuple(search_result.get_state(idx) for idx in path)
        dists = tuple(float(d) for d in jax.device_get(reverse_dists[: len(path)])[::-1])

        return SolutionTrace.from_raw(
            solved=True,
            raw_actions=raw_actions,
            action_pad=action_pad,
            states=states,
            dists=dists,
        )

    def to_expansion_trace(search_result) -> ExpansionTrace | None:
        """Return the host-side expansion trace for evaluation adapters."""
        solved_index = None
        if bool(jax.device_get(search_result.solved)):
            solved_index = int(jax.device_get(search_result.solved_idx.hashidx.index))
        return ExpansionTrace.from_raw(
            pop_generation=search_result.pop_generation,
            cost=search_result.cost,
            dist=search_result.dist,
            parent_indices=search_result.parent.hashidx.index,
            solved_index=solved_index,
        )

    def get_state(search_result, idx: HashIdx) -> Puzzle.State:
        """
        Get the state from the hash table.
        """
        return search_result.hashtable[idx]

    def get_cost(search_result, idx: HashIdx) -> jax.Array:
        """
        Get the cost of the state from the cost array.
        """
        return search_result.cost[idx.index]

    def get_dist(search_result, idx: HashIdx) -> jax.Array:
        """
        Get the distance of the state from the distance array.
        """
        return search_result.dist[idx.index]
