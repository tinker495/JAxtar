"""
Eager expansion core (A*).

An eager search generates and scores every successor of the popped batch before
queueing, so its priority queue holds `Current` states. Shared buffers and queue
helpers live in `common.py`.
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import BGPQ, HashIdx, base_dataclass

from JAxtar.annotate import KEY_DTYPE
from JAxtar.stars.common import (
    SEARCH_RESULT_STATIC_FIELDS,
    Current,
    SearchResult,
    insert_start,
    merge_masked_batches,
    record_pq_pop,
    reinsert_refill_overflow,
    search_continues,
    select_open_promotion,
    should_continue_queue_refill,
    should_promote_from_open,
)


@base_dataclass
class LoopState:
    """
    Loop state of the eager search (A*).
    Tracks hash indices, costs, and masks; states are fetched from the hash table on demand.
    """

    search_result: "EagerSearchResult"
    solve_config: Puzzle.SolveConfig
    params: Any
    current: Current
    filled: jax.Array


@base_dataclass(static_fields=SEARCH_RESULT_STATIC_FIELDS)
class EagerSearchResult(SearchResult):
    """Search result whose priority queue holds `Current` states (eager expansion)."""

    @staticmethod
    @partial(
        jax.jit,
        static_argnums=(0, 1, 2, 3, 4),
        static_argnames=("expansion_margin",),
    )
    def build(
        statecls: Puzzle.State,
        batch_size: int,
        max_nodes: int,
        action_size: int,
        expansion_margin: float = jnp.inf,
        min_pop: int = 1,
        seed=42,
        emit_workload_signature: bool = False,
    ) -> "EagerSearchResult":
        """Creates an eager search result; see `SearchResult._build` for the arguments."""
        return SearchResult._build(
            EagerSearchResult,
            Current,
            statecls,
            batch_size,
            max_nodes,
            action_size,
            expansion_margin,
            min_pop,
            seed,
            emit_workload_signature,
        )

    def _pop_and_refill_queue(
        search_result,
        queue: BGPQ,
        *,
        limit_by_focal_bound: bool,
        allow_wave_advance: jax.Array,
        remaining_cap: jax.Array,
    ) -> tuple[BGPQ, jax.Array, Current, jax.Array, jax.Array]:
        """Pop and refill a single eager queue until filled or bounded by the active wave."""
        batch_size = search_result.batch_size
        queue, min_key, min_val = queue.delete_mins()
        delete_calls0 = jnp.array(1, dtype=jnp.int32)
        min_key = search_result.mask_unoptimal(min_key, min_val)
        popped0 = jnp.sum(jnp.isfinite(min_key)).astype(jnp.int32)
        buffer = jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE)
        buffer_val = Current.default((batch_size,))

        def _cond(state):
            q, key, _, _, _, _, _ = state
            return should_continue_queue_refill(
                search_result,
                q,
                key,
                limit_by_focal_bound=limit_by_focal_bound,
                allow_wave_advance=allow_wave_advance,
                remaining_cap=remaining_cap,
            )

        def _body(state):
            q, key, val, _, _, delete_calls, popped_total = state
            q, new_key, new_val = q.delete_mins()
            new_key = search_result.mask_unoptimal(new_key, new_val)
            new_popped = jnp.sum(jnp.isfinite(new_key)).astype(jnp.int32)
            main_keys, main_vals, overflow_keys, overflow_vals = _unique_sort_merge_and_split(
                key, val, new_key, new_val, batch_size
            )
            return (
                q,
                main_keys,
                main_vals,
                overflow_keys,
                overflow_vals,
                delete_calls + jnp.array(1, dtype=jnp.int32),
                popped_total + new_popped,
            )

        (
            queue,
            min_key,
            min_val,
            overflow_keys,
            overflow_vals,
            delete_calls,
            popped_total,
        ) = jax.lax.while_loop(
            _cond,
            _body,
            (queue, min_key, min_val, buffer, buffer_val, delete_calls0, popped0),
        )
        queue = reinsert_refill_overflow(queue, overflow_keys, overflow_vals, delete_calls)
        return queue, min_key, min_val, delete_calls, popped_total

    def pop_full(search_result) -> tuple["EagerSearchResult", Current, jax.Array]:
        """
        Removes and returns the next expansion batch.

        When ``fixed_batch_pop`` is True (``expansion_margin = inf``), pops a full batch
        directly from ``priority_queue``. Otherwise runs Disjoint-Partition Batched Focal:
        expands full batches from ``focal_queue`` (guidance-ordered), tops up partial
        batches within the same active wave from ``priority_queue`` (OPEN), and advances
        to the next unweighted-f wave ``f <= f_min + margin`` only when ``focal_queue``
        empties.
        """
        batch_size = search_result.batch_size
        false_bool = jnp.array(False, dtype=jnp.bool_)
        if search_result.fixed_batch_pop:
            (
                next_queue,
                min_key,
                min_val,
                delete_calls,
                popped_total,
            ) = search_result._pop_and_refill_queue(
                search_result.priority_queue,
                limit_by_focal_bound=False,
                allow_wave_advance=false_bool,
                remaining_cap=jnp.array(batch_size, dtype=jnp.int32),
            )
            search_result.priority_queue = next_queue
            final_process_mask = jnp.isfinite(min_key)
        else:
            assert search_result.focal_queue is not None
            zero_i32 = jnp.array(0, dtype=jnp.int32)
            empty_key = jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE)
            default_current = Current(
                hashidx=HashIdx.default((batch_size,)),
                cost=jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE),
            )

            # 1. Pop from FOCAL when non-empty (0/1-trip fori_loop avoids lax.cond D2D copy).
            def _pop_focal(_, carry):
                fq, _, _, d_calls, p_total = carry
                fq, fk, fv, fd, fp = search_result._pop_and_refill_queue(
                    fq,
                    limit_by_focal_bound=False,
                    allow_wave_advance=false_bool,
                    remaining_cap=jnp.array(batch_size, dtype=jnp.int32),
                )
                return fq, fk, fv, d_calls + fd, p_total + fp

            (
                focal_queue,
                focal_key,
                focal_val,
                delete_calls,
                popped_total,
            ) = jax.lax.fori_loop(
                0,
                (search_result.focal_queue.size > 0).astype(jnp.int32),
                _pop_focal,
                (search_result.focal_queue, empty_key, default_current, zero_i32, zero_i32),
            )
            search_result.focal_queue = focal_queue

            focal_filled = jnp.isfinite(focal_key)
            focal_count, need_promote = should_promote_from_open(search_result, focal_filled)

            # 2. When FOCAL drained, promote the active/next wave from OPEN.
            def _promote_from_open(_, carry):
                open_q, cur_bound, cur_val, cur_mask, d_calls, p_total = carry
                rem_cap = jnp.array(batch_size, dtype=jnp.int32) - focal_count
                open_q, o_key, o_val, o_del, o_pop = search_result._pop_and_refill_queue(
                    open_q,
                    limit_by_focal_bound=True,
                    allow_wave_advance=focal_count == 0,
                    remaining_cap=rem_cap,
                )
                open_q, next_bound, promoted = select_open_promotion(
                    open_q,
                    o_key,
                    o_val,
                    cur_bound=cur_bound,
                    expansion_margin=search_result.expansion_margin,
                    focal_count=focal_count,
                    rem_cap=rem_cap,
                )

                merged_val, merged_mask = merge_masked_batches(
                    cur_mask, cur_val, promoted, o_val, default_current
                )
                # Deduplicate across FOCAL + promoted OPEN so scatter indices stay unique.
                merged_mask = xnp.unique_mask(merged_val.hashidx, merged_val.cost, merged_mask)
                return open_q, next_bound, merged_val, merged_mask, d_calls + o_del, p_total + o_pop

            (
                next_open_q,
                next_bound,
                min_val,
                final_process_mask,
                delete_calls,
                popped_total,
            ) = jax.lax.fori_loop(
                0,
                need_promote.astype(jnp.int32),
                _promote_from_open,
                (
                    search_result.priority_queue,
                    search_result.focal_bound,
                    focal_val,
                    focal_filled,
                    delete_calls,
                    popped_total,
                ),
            )
            search_result.priority_queue = next_open_q
            search_result.focal_bound = next_bound

        search_result = record_pq_pop(search_result, final_process_mask, delete_calls, popped_total)

        # Same scalar for every selected index, so duplicates cannot disagree.
        search_result.pop_generation = xnp.update_on_condition(
            search_result.pop_generation,
            min_val.hashidx.index,
            final_process_mask,
            search_result.pop_count,
            unique_indices=True,
        )
        search_result.pop_count += 1

        return search_result, min_val, final_process_mask

    def mask_unoptimal(search_result, min_key: jax.Array, min_current: Current) -> jax.Array:
        """
        Mask the unoptimal states.
        """
        optimal = jnp.less_equal(min_current.cost, search_result.get_cost(min_current.hashidx))
        return jnp.where(optimal, min_key, jnp.inf)


def unique_sort(key: jax.Array, val: Current, size: int | None = None) -> tuple[jax.Array, Current]:
    """
    Sorts the keys and corresponding values.

    Args:
        key (jax.Array): Array of keys.
        val (Current): Array of values.
        size (int | None): Optional static length for the sort index array.

    Returns:
        tuple:
            - sorted_key (jax.Array): Sorted array of keys.
            - sorted_val (Current): Values corresponding to the sorted keys.
    """
    n = key.shape[-1] if size is None else size
    filled = jnp.isfinite(key)
    mask = xnp.unique_mask(val.hashidx, val.cost, filled)
    key = jnp.where(mask, key, jnp.inf)
    sorted_key, sorted_idx = jax.lax.sort_key_val(key, jnp.arange(n))
    sorted_val = val[sorted_idx]
    return sorted_key, sorted_val


# Helper to merge, sort, and split two batches of nodes
def _unique_sort_merge_and_split(k1, v1, k2, v2, batch_size: int):
    merged_key = jnp.concatenate([k1, k2])
    merged_val = xnp.concatenate([v1, v2])
    merged_size = batch_size * 2

    # Sort and remove duplicates from the combined batch
    sorted_key, sorted_val = unique_sort(merged_key, merged_val, merged_size)

    # Split into a main batch and an overflow batch
    main_keys = sorted_key[:batch_size]
    main_vals = sorted_val[:batch_size]
    overflow_keys = sorted_key[batch_size:]
    overflow_vals = sorted_val[batch_size:]
    return main_keys, main_vals, overflow_keys, overflow_vals


def init_eager_loop_state(
    puzzle: Puzzle,
    search_result: EagerSearchResult,
    solve_config: Puzzle.SolveConfig,
    start: Puzzle.State,
    params: Any,
    sr_batch_size: int,
):
    hash_idx = insert_start(search_result, start)
    hash_idxs = xnp.pad(hash_idx, (0, sr_batch_size - 1))
    costs = jnp.full((sr_batch_size,), jnp.inf, dtype=KEY_DTYPE).at[0].set(0)
    filled = jnp.zeros(sr_batch_size, dtype=jnp.bool_).at[0].set(True)

    return LoopState(
        search_result=search_result,
        solve_config=solve_config,
        params=params,
        current=Current(hashidx=hash_idxs, cost=costs),
        filled=filled,
    )


def eager_loop_condition(puzzle: Puzzle, loop_state: LoopState):
    search_result = loop_state.search_result
    states = search_result.get_state(loop_state.current.hashidx)
    return search_continues(
        puzzle, search_result, loop_state.solve_config, states, loop_state.filled
    )
