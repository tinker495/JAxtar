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
import numpy as np
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import (
    BGPQ,
    FieldDescriptor,
    HashIdx,
    HashTable,
    Xtructurable,
    base_dataclass,
)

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
from JAxtar.utils.array_ops import pack_active_prefix

POP_BATCH_FILLED_RATIO = 0.99  # ratio of batch to be filled before popping

SearchResultT = TypeVar("SearchResultT", bound="SearchResult")

# Fields every search result keeps as static pytree metadata; families may add more.
SEARCH_RESULT_STATIC_FIELDS = ("action_size", "fixed_batch_pop")


def resolve_min_expand_states(
    batch_size: int,
    action_size: int,
    is_reversible: bool,
    expansion_margin: float,
) -> int:
    """Compute the minimum states to expand so one step refills ~1 BGPQ insert block.

    BGPQ pops and inserts operate on fixed ``batch_size`` blocks, independent of the
    neural evaluator's ``MIN_EVAL_BATCH_SIZE`` padding floor. Expanding ``k`` states
    produces roughly ``k * estimated_successors`` insertions — assuming the default
    ``look_ahead_pruning=True`` on deferred builders (``astar_d``, ``bi_astar_d``,
    ``qstar``, ``bi_qstar``) prunes reverse/visited edges before queueing — so
    ``ceil(batch_size / estimated_successors)`` targets one full insert block
    (passing ``look_ahead_pruning=False`` queues up to ``k * action_size`` entries
    and still meets this block target). Capped at
    ``max(1, int(POP_BATCH_FILLED_RATIO * batch_size))`` so the floor stays aligned
    with the refill target, and kept at ``1`` when ``expansion_margin == 0`` to avoid
    expanding beyond the exact minimum-score tier.
    """
    if float(expansion_margin) == 0.0:
        return 1
    estimated_successors = max(1, action_size - int(is_reversible))
    raw_floor = (batch_size + estimated_successors - 1) // estimated_successors
    refill_cap = max(1, int(POP_BATCH_FILLED_RATIO * batch_size))
    return max(1, min(raw_floor, refill_cap))


def select_best_solved_idx(current: "Current", solved: jax.Array) -> "Current":
    """Return the solved candidate in the batch with minimum path cost (g-value)."""
    solved_costs = jnp.where(solved, current.cost, jnp.inf)
    return current[jnp.argmin(solved_costs)]


def should_continue_refill(search_result: "SearchResult", key: jax.Array) -> jax.Array:
    """Return whether the PQ refill loop should pop another block before selection."""
    pq_not_empty = search_result.priority_queue.size > 0
    filled = jnp.isfinite(key)
    not_full_enough = jnp.mean(filled) < POP_BATCH_FILLED_RATIO
    if search_result.fixed_batch_pop:
        return jnp.logical_and(pq_not_empty, not_full_enough)

    # Keep refilling until at least `min_expand_states` valid candidates exist, or while
    # the batch still has room and the queue minimum remains within the expansion margin.
    valid_count = jnp.sum(filled, dtype=jnp.int32)
    best_key = jnp.min(jnp.where(filled, key, jnp.inf)).astype(jnp.float32)
    threshold = best_key + search_result.expansion_margin.astype(jnp.float32) + 1e-6
    pq_min = search_result.priority_queue.min_key.astype(jnp.float32)
    below_floor = valid_count < search_result.min_expand_states
    within_margin = jnp.logical_and(not_full_enough, pq_min <= threshold)
    return jnp.logical_and(pq_not_empty, jnp.logical_or(below_floor, within_margin))


def select_expansion_batch(
    search_result: SearchResultT,
    key: jax.Array,
    value: Xtructurable,
    overflow_keys: jax.Array,
    overflow_vals: Xtructurable,
    delete_calls: jax.Array,
) -> tuple[SearchResultT, jax.Array]:
    """Select candidates to expand and stage overflow/rejected rows for the next PQ insert.

    Deferring reinsertion avoids standalone pop-time heapify walks: the staged sorted rows
    are prepended to the next step's ``insert_priority_queue_batches`` call so BGPQ's
    multi-row wavefront sinks overflow, margin-rejected, and newly expanded rows together
    in their original ``[overflow, rejected, new_candidates]`` order.
    """
    filled = jnp.isfinite(key)
    has_ovf = jnp.logical_and(delete_calls > 1, jnp.isfinite(overflow_keys[0]))
    key_dtype = search_result.pending_pq_keys.dtype

    if search_result.fixed_batch_pop:
        pending_keys = overflow_keys[jnp.newaxis, :].astype(key_dtype)
        pending_vals = xnp.expand_dims(overflow_vals, axis=0)
        search_result = replace(
            search_result,
            pending_pq_keys=pending_keys,
            pending_pq_vals=pending_vals,
            pending_pq_rows=has_ovf.astype(jnp.int32),
        )
        return search_result, filled

    # Guard with `where(filled, key, inf)` so in-place invalidation or non-finite entries
    # cannot corrupt the margin threshold. Compare in float32 so float16 ULP rounding and
    # overflow cannot swallow small margins.
    best_key = jnp.min(jnp.where(filled, key, jnp.inf)).astype(jnp.float32)
    threshold = best_key + search_result.expansion_margin.astype(jnp.float32) + 1e-6
    process_mask = jnp.less_equal(key.astype(jnp.float32), threshold)
    min_expand_mask = jnp.cumsum(filled, dtype=jnp.int32) <= search_result.min_expand_states
    selected = filled & (process_mask | min_expand_mask)
    rejected = filled & ~selected

    (rej_keys, rej_vals), _ = pack_active_prefix(
        rejected,
        (key, value),
        (jnp.full_like(key, jnp.inf), type(value).default(key.shape)),
    )
    has_rej = jnp.any(rejected)

    # Keep [overflow, rejected] contiguous at rows 0..pending_rows-1 so the next
    # insert_sorted_rows call preserves exact sequential reinsertion order.
    row0_keys = jnp.where(has_ovf, overflow_keys, rej_keys)
    row0_vals = xnp.where(has_ovf, overflow_vals, rej_vals)
    pending_keys = jnp.stack([row0_keys, rej_keys], axis=0).astype(key_dtype)
    pending_vals = xnp.stack([row0_vals, rej_vals], axis=0)
    search_result = replace(
        search_result,
        pending_pq_keys=pending_keys,
        pending_pq_vals=pending_vals,
        pending_pq_rows=has_ovf.astype(jnp.int32) + has_rej.astype(jnp.int32),
    )
    return search_result, selected


def insert_priority_queue_batches(
    search_result: SearchResultT,
    keys,
    vals,
    masks: jax.Array,
    *,
    presorted: bool = False,
    prefix_rows: bool = False,
) -> SearchResultT:
    """Insert staged pop-reinsert rows and action-major candidate batches into the PQ.

    Shared by both expansion families (single and bidirectional) to keep
    insertion semantics identical before the family's pop.
    ``presorted`` skips BGPQ's per-row sort when the flattened candidate set
    was already sorted before being split into rows.
    ``prefix_rows`` is the caller's promise that the selected entries occupy a
    prefix of the flattened batch (eager A* partitions candidates that way, deferred
    variants sort them globally), so pending rows and the first
    ``ceil(count / row_width)`` candidate rows go through BGPQ's multi-row insert
    in one batched wavefront instead of separate pop-time and expand-time walks.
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

    def _sort_row(key_row: jax.Array, val_row: Xtructurable):
        sorted_key, sorted_idx = jax.lax.sort_key_val(
            key_row, jnp.arange(key_row.shape[0]), is_stable=True
        )
        return sorted_key, val_row[sorted_idx]

    n_pending = search_result.pending_pq_rows
    if prefix_rows:
        row_width = keys.shape[1]
        n_new = (jnp.sum(masks, dtype=jnp.int32) + row_width - 1) // row_width
        if not presorted:
            # Sort only the new candidate rows (gated on n_new > 0) before merging with
            # already-sorted pending rows: this avoids re-sorting pending rows and keeps
            # the batched sort at (action_size, batch_size) inside the GPU command buffer.
            keys, vals = jax.lax.fori_loop(
                0,
                (n_new > 0).astype(jnp.int32),
                lambda _, carry: jax.vmap(_sort_row)(*carry),
                (keys, vals),
            )

        max_pending = search_result.pending_pq_keys.shape[0]
        total_slots = max_pending + keys.shape[0]

        combined_keys = jnp.concatenate([search_result.pending_pq_keys, keys], axis=0)
        combined_vals = xnp.concatenate([search_result.pending_pq_vals, vals], axis=0)
        idx = jnp.arange(total_slots, dtype=jnp.int32)
        # Drop the unused (max_pending - n_pending) gap between pending rows and new
        # candidate rows; trailing slots past n_pending + n_new are unread and clamped
        # in-bounds so the gather never indexes past total_slots - 1.
        src_idx = jnp.minimum(
            jnp.where(idx < n_pending, idx, idx + (max_pending - n_pending)),
            total_slots - 1,
        )
        merged_keys = combined_keys[src_idx]
        merged_vals = combined_vals[src_idx]

        search_result.priority_queue = search_result.priority_queue.insert_sorted_rows(
            merged_keys, merged_vals, n_pending + n_new
        )
        search_result.pending_pq_rows = jnp.array(0, dtype=jnp.int32)
    else:
        search_result.priority_queue = search_result.priority_queue.insert_sorted_rows(
            search_result.pending_pq_keys, search_result.pending_pq_vals, n_pending
        )
        search_result.pending_pq_rows = jnp.array(0, dtype=jnp.int32)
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


def record_pq_pop(
    search_result: SearchResultT,
    process_mask: jax.Array,
    delete_calls: jax.Array,
    popped_total: jax.Array,
) -> SearchResultT:
    """Add one pop's priority-queue workload counters when the xtr_* counters are enabled."""

    def update(sr: SearchResultT) -> SearchResultT:
        processed = jnp.sum(process_mask).astype(jnp.int32)
        return replace(
            sr,
            xtr_steps=sr.xtr_steps + jnp.array(1, dtype=jnp.int32),
            xtr_pq_delete_calls=sr.xtr_pq_delete_calls + delete_calls,
            xtr_pq_popped_items=sr.xtr_pq_popped_items + popped_total,
            xtr_pq_processed_items=sr.xtr_pq_processed_items + processed,
            xtr_pq_requeued_items=sr.xtr_pq_requeued_items + (popped_total - processed),
            xtr_pq_heap_size_sum=sr.xtr_pq_heap_size_sum
            + sr.priority_queue.heap_size.astype(jnp.int32),
            xtr_pq_buffer_size_sum=sr.xtr_pq_buffer_size_sum
            + sr.priority_queue.buffer_size.astype(jnp.int32),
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
        min_expand_states (jax.Array): Minimum number of states selected to expand per
                search step under finite `expansion_margin`.
        cost (jax.Array): Cost array tracking path costs to each state (g value)
        dist (jax.Array): Distance array storing calculated heuristic or Q values
        parent (Parent): Array storing parent state indices for path reconstruction
        solved (jax.Array): Boolean flag indicating if a solution has been found
        solved_idx (Current): Index of the solved state in the hash table
    """

    hashtable: HashTable  # hash table
    priority_queue: BGPQ  # priority queue
    pending_pq_keys: jax.Array  # staged sorted pop overflow/rejected keys for next insert
    pending_pq_vals: Xtructurable  # staged sorted pop overflow/rejected queue payloads
    pending_pq_rows: jax.Array  # active row count in pending_pq_keys/vals (0..max_pending)
    action_size: int  # number of actions available from each state
    expansion_margin: jax.Array  # additive candidate score slack above the best score
    min_expand_states: jax.Array  # minimum states selected to expand per step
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
        min_expand_states: int,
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
            min_expand_states (int): Minimum number of states selected to expand per
                step when `expansion_margin` is finite (`1 <= min_expand_states <= batch_size`).
            seed (int): Random seed for hash function initialization
            emit_workload_signature (bool): Enables the xtr_* workload counters
        """
        margin_val = float(expansion_margin)
        if math.isnan(margin_val) or margin_val < 0.0:
            raise ValueError(f"expansion_margin must be >= 0 or inf, got {expansion_margin!r}.")
        min_expand_val = int(min_expand_states)
        if min_expand_val < 1 or min_expand_val > batch_size:
            raise ValueError(
                f"min_expand_states must be in [1, {batch_size}], got {min_expand_states!r}."
            )
        hashtable: HashTable = HashTable.build(
            statecls, seed, max_nodes, CUCKOO_TABLE_N, HASH_SIZE_MULTIPLIER
        )
        priority_queue = BGPQ.build(max_nodes, batch_size, queue_value, KEY_DTYPE)
        fixed_batch_pop = math.isinf(margin_val)
        max_pending = 1 if fixed_batch_pop else 2
        pending_pq_keys = jnp.full((max_pending, batch_size), jnp.inf, dtype=KEY_DTYPE)
        pending_pq_vals = queue_value.default((max_pending, batch_size))
        pending_pq_rows = jnp.array(0, dtype=jnp.int32)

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
            pending_pq_keys=pending_pq_keys,
            pending_pq_vals=pending_pq_vals,
            pending_pq_rows=pending_pq_rows,
            action_size=action_size,
            expansion_margin=jnp.asarray(margin_val, dtype=jnp.float32),
            min_expand_states=jnp.asarray(min_expand_val, dtype=jnp.int32),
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

    def _read_solved_path(search_result) -> tuple[np.ndarray, jax.Array]:
        """Return forward-ordered slots and reverse-order distances from the parent walk."""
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
            costs = [float(val) for val in path_costs[:length]]
            dists = [float(val) for val in path_dists[:length]]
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
        return path_idx[:length][::-1], path_dists

    def _get_solved_path(search_result) -> list[Parent]:
        """Get the edges from the start to the solved state, in path order."""
        slots, _ = search_result._read_solved_path()
        return [search_result.parent[int(child)] for child in slots[1:]]

    def to_solution_trace(
        search_result,
        *,
        puzzle: Puzzle | None = None,
    ) -> SolutionTrace:
        """Return the host-side solution trace for CLI/evaluation adapters."""
        if not bool(jax.device_get(search_result.solved)):
            return SolutionTrace.unsolved()

        action_pad = action_pad_int(ACTION_DTYPE)
        slots, reverse_dists = search_result._read_solved_path()
        # Each child owns its incoming action. Transfer the path's actions together
        # before host normalization would synchronize on each scalar.
        raw_actions = jax.device_get(search_result.parent.action[slots[1:]])
        path = [HashIdx(index=jnp.uint32(slot)) for slot in slots[:-1]]
        path.append(search_result.solved_idx.hashidx)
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
