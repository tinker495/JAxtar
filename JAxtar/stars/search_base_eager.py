"""
Eager expansion core (A*).

An eager search generates and scores every successor of the popped batch before
queueing, so its priority queue holds `Current` states. Shared buffers and queue
helpers live in `common.py`.
"""

from functools import partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import HashIdx, base_dataclass

from heuristic.heuristic_base import Heuristic
from JAxtar.annotate import KEY_DTYPE, MIN_EVAL_BATCH_SIZE
from JAxtar.utils.batch_switcher import (
    build_eval_radices,
    eval_pad_tail,
    select_radix_branch,
)
from JAxtar.stars.common import (
    SEARCH_RESULT_STATIC_FIELDS,
    Current,
    SearchResult,
    insert_start,
    record_pq_pop,
    reinsert_refill_overflow,
    search_continues,
    select_expansion_batch,
    should_continue_refill,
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
        static_argnums=(0, 1, 2, 3, 4, 5),
        static_argnames=(
            "statecls",
            "batch_size",
            "max_nodes",
            "action_size",
            "expansion_margin",
            "min_expand_states",
        ),
    )
    def build(
        statecls: Puzzle.State,
        batch_size: int,
        max_nodes: int,
        action_size: int,
        expansion_margin: float = jnp.inf,
        min_expand_states: int = 1,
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
            min_expand_states,
            seed,
            emit_workload_signature,
        )

    @property
    def ht_insert_batch_size(self) -> int:
        """Eager expansion inserts all ``action_size * batch_size`` candidates per step."""
        return self.action_size * self.batch_size

    def pop_full(search_result) -> tuple["EagerSearchResult", Current, jax.Array]:
        """
        Removes and returns the minimum elements from the priority queue while maintaining
        the heap property. This function handles batched operations efficiently,
        respecting `expansion_margin` to control search width without losing nodes.

        Args:
            search_result (SearchResult): The current search state

        Returns:
            tuple: Contains:
                - Updated SearchResult
                - A batch of the best values to be processed
                - A boolean mask indicating which entries in the batch are valid
        """

        # 1. Get an initial batch from the Priority Queue (PQ)
        search_result.priority_queue, min_key, min_val = search_result.priority_queue.delete_mins()
        delete_calls0 = jnp.array(1, dtype=jnp.int32)
        min_key = search_result.mask_unoptimal(min_key, min_val)
        popped0 = jnp.sum(jnp.isfinite(min_key)).astype(jnp.int32)
        batch_size = search_result.batch_size
        buffer = jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE)
        buffer_val = Current.default((batch_size,))

        # 2. Loop to fill the batch if it's not full of valid nodes
        def _cond(state):
            search_result, key, _, _, _, _, _ = state
            return should_continue_refill(search_result, key)

        def _body(state):
            search_result, key, val, _, _, delete_calls, popped_total = state
            # Pop new nodes from PQ
            (
                search_result.priority_queue,
                new_key,
                new_val,
            ) = search_result.priority_queue.delete_mins()
            new_key = search_result.mask_unoptimal(new_key, new_val)
            new_popped = jnp.sum(jnp.isfinite(new_key)).astype(jnp.int32)

            # Merge current batch with new nodes, splitting into main and overflow
            main_keys, main_vals, overflow_keys, overflow_vals = _unique_sort_merge_and_split(
                key, val, new_key, new_val, batch_size
            )
            return (
                search_result,
                main_keys,
                main_vals,
                overflow_keys,
                overflow_vals,
                delete_calls + jnp.array(1, dtype=jnp.int32),
                popped_total + new_popped,
            )

        # Run the loop until we have a full batch of the best available nodes
        (
            search_result,
            min_key,
            min_val,
            overflow_keys,
            overflow_vals,
            delete_calls,
            popped_total,
        ) = jax.lax.while_loop(
            _cond,
            _body,
            (search_result, min_key, min_val, buffer, buffer_val, delete_calls0, popped0),
        )

        search_result.priority_queue = reinsert_refill_overflow(
            search_result.priority_queue, overflow_keys, overflow_vals, delete_calls
        )

        next_queue, final_process_mask = select_expansion_batch(
            search_result.priority_queue,
            min_key,
            min_val,
            expansion_margin=search_result.expansion_margin,
            min_expand_states=search_result.min_expand_states,
            fixed_batch_pop=search_result.fixed_batch_pop,
        )

        search_result = record_pq_pop(search_result, final_process_mask, delete_calls, popped_total)

        search_result.priority_queue = next_queue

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


def unique_sort(key: jax.Array, val: Current) -> tuple[jax.Array, Current]:
    """
    Sorts the keys and corresponding values.

    Args:
        key (jax.Array): Array of keys.
        val (Current): Array of values.

    Returns:
        tuple:
            - sorted_key (jax.Array): Sorted array of keys.
            - sorted_val (Current): Values corresponding to the sorted keys.
    """
    filled = jnp.isfinite(key)
    mask = xnp.unique_mask(val.hashidx, val.cost, filled)
    key = jnp.where(mask, key, jnp.inf)
    return xnp.sort_by_key(key, val, axis=0, descending=False, stable=True)


# Helper to merge, sort, and split two batches of nodes
def _unique_sort_merge_and_split(k1, v1, k2, v2, batch_size: int):
    merged_key = jnp.concatenate([k1, k2])
    merged_val = xnp.concatenate([v1, v2])

    # Sort and remove duplicates from the combined batch
    sorted_key, sorted_val = unique_sort(merged_key, merged_val)

    # Split into a main batch and an overflow batch
    main_keys = sorted_key[:batch_size]
    main_vals = sorted_val[:batch_size]
    overflow_keys = sorted_key[batch_size:]
    overflow_vals = sorted_val[batch_size:]
    return main_keys, main_vals, overflow_keys, overflow_vals


def build_eager_heuristic_evaluator(
    heuristic: Heuristic,
    *,
    action_size: int,
    batch_size: int,
    is_reversible: bool = False,
) -> Callable[[Any, Puzzle.State, HashIdx, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Build a dynamic heuristic evaluator for prefix-packed eager A*/Bi-A* candidates.

    Expects flattened candidates already partitioned by ``stable_partition_three`` so all
    new states sit in prefix ``[0, n_new)``. Decouples neural inference batch sizing from
    the PQ/HashTable ``batch_size`` via ``heuristic.preferred_eval_batch_size``:

    - **Direct mode (analytic, ``preferred_eval_batch_size is None``):** Evaluates all
      ``action_size * batch_size`` candidates in one unbranched call.
    - **Single-Loop Multi-Radix mode (neural):** One ``while_loop(cur < n_new)`` over at
      most three L2-resident radices, updating ``dist`` and cached heuristic values in place
      inside each radix branch so XLA aliases the carried buffers without extra copies and
      keeps compiled model traces O(1).

    Returns ``(updated_dist, heurs)`` where ``heurs`` has shape ``(action_size, batch_size)``.
    """
    flat_size = action_size * batch_size
    unflatten_shape = (action_size, batch_size)
    heuristic_fn = heuristic.batched_distance
    preferred_cap = heuristic.preferred_eval_batch_size

    if preferred_cap is None:

        def direct_eval(
            params: Any,
            flat_neighbours: Puzzle.State,
            flat_hash_idx: HashIdx,
            flat_new_mask: jax.Array,
            dist: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            cached = dist[flat_hash_idx.index]
            eval_heurs = heuristic_fn(params, flat_neighbours).astype(KEY_DTYPE)
            dist = xnp.update_on_condition(
                dist, flat_hash_idx.index, flat_new_mask, eval_heurs, unique_indices=True
            )
            heurs = jnp.where(flat_new_mask, eval_heurs, cached).reshape(unflatten_shape)
            return dist, heurs

        return direct_eval

    effective_max = (
        (action_size - 1) * batch_size if is_reversible and action_size >= 2 else flat_size
    )
    radices, fold_thresholds = build_eval_radices(
        flat_size,
        preferred_batch_size=preferred_cap,
        min_batch_size=min(MIN_EVAL_BATCH_SIZE, flat_size),
        effective_max_size=effective_max,
    )
    pad_tail = eval_pad_tail(flat_size, radices)
    padded_size = flat_size + pad_tail

    def multi_radix_eval(
        params: Any,
        flat_neighbours: Puzzle.State,
        flat_hash_idx: HashIdx,
        flat_new_mask: jax.Array,
        dist: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        n_new = jnp.sum(flat_new_mask, dtype=jnp.int32)
        flat_heurs = dist[flat_hash_idx.index]
        flat_indices = flat_hash_idx.index

        if pad_tail > 0:
            padded_neighbours = xnp.pad(flat_neighbours, (0, pad_tail))
            padded_indices = jnp.pad(flat_indices, (0, pad_tail), constant_values=0)
            padded_mask = jnp.pad(flat_new_mask, (0, pad_tail), constant_values=False)
            padded_heurs = jnp.pad(flat_heurs, (0, pad_tail), constant_values=jnp.inf)
        else:
            padded_neighbours = flat_neighbours
            padded_indices = flat_indices
            padded_mask = flat_new_mask
            padded_heurs = flat_heurs

        def _make_step(
            r: int,
        ) -> Callable[
            [Any, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]
        ]:
            step_i32 = jnp.int32(r)

            def _step(
                params_: Any, cur: jax.Array, cur_dist: jax.Array, cur_heurs: jax.Array
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                st_sl = jax.tree_util.tree_map(
                    lambda x: jax.lax.dynamic_slice_in_dim(x, cur, r, axis=0), padded_neighbours
                )
                idx_sl = jax.lax.dynamic_slice_in_dim(padded_indices, cur, r, axis=0)
                msk_sl = jax.lax.dynamic_slice_in_dim(padded_mask, cur, r, axis=0)
                old_sl = jax.lax.dynamic_slice_in_dim(cur_heurs, cur, r, axis=0)
                vals = heuristic_fn(params_, st_sl).astype(KEY_DTYPE)
                cur_dist = xnp.update_on_condition(
                    cur_dist, idx_sl, msk_sl, vals, unique_indices=True
                )
                # Preserve cached dists on non-new lanes (improved old states in the final chunk).
                merged = jnp.where(msk_sl, vals, old_sl)
                cur_heurs = jax.lax.dynamic_update_slice_in_dim(cur_heurs, merged, cur, axis=0)
                return cur + step_i32, cur_dist, cur_heurs

            return _step

        def _cond(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
            cur, _, _ = carry
            return cur < n_new

        if len(radices) == 1:
            single_step = _make_step(radices[0])

            def _body(
                carry: tuple[jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                cur, cur_dist, cur_heurs = carry
                return single_step(params, cur, cur_dist, cur_heurs)
        else:
            branches = tuple(_make_step(r) for r in radices)

            def _body(
                carry: tuple[jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                cur, cur_dist, cur_heurs = carry
                branch_idx = select_radix_branch(
                    cur, n_new - cur, radices, fold_thresholds, padded_size
                )
                return jax.lax.switch(branch_idx, branches, params, cur, cur_dist, cur_heurs)

        _, dist, padded_heurs = jax.lax.while_loop(_cond, _body, (jnp.int32(0), dist, padded_heurs))
        heurs = padded_heurs[:flat_size].reshape(unflatten_shape)
        return dist, heurs

    return multi_radix_eval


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
