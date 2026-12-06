"""
Deferred expansion core (A*-D, Q*).

A deferred search queues each (parent, action) edge with a score derived from the
parent and generates the successor only when the edge is popped, so its priority
queue holds `DeferredEdge` entries. Shared buffers and queue helpers live in
`common.py`.
"""

from dataclasses import replace
from functools import partial
from typing import Annotated, Any, Callable

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import (
    BGPQ,
    FieldDescriptor,
    HashIdx,
    ResolvedHashSlots,
    Xtructurable,
    base_dataclass,
)

from JAxtar.annotate import ACTION_DTYPE, KEY_DTYPE
from JAxtar.stars.common import (
    SEARCH_RESULT_STATIC_FIELDS,
    Current,
    Parent,
    SearchResult,
    insert_focal_batches,
    insert_priority_queue_batches,
    insert_start,
    merge_masked_batches,
    record_pq_pop,
    reinsert_refill_overflow,
    search_continues,
    select_open_promotion,
    should_continue_queue_refill,
    should_promote_from_open,
)
from JAxtar.utils.array_ops import pack_active_prefix


class DeferredEdge(Xtructurable):
    """A queued (parent, action) edge with its heuristic or Q estimate."""

    parent: Annotated[Parent, FieldDescriptor.scalar(dtype=Parent)]
    dist: Annotated[jax.Array, FieldDescriptor.scalar(dtype=KEY_DTYPE)]


@base_dataclass
class LoopStateWithStates:
    """
    Loop state of the deferred search (A*-D, Q*); carries the already-expanded current states.

    This avoids an extra `HashTable.__getitem__` / gather of the same states in both
    the loop condition and body; the states were already materialized during
    `pop_full_with_actions`.
    """

    search_result: "DeferredSearchResult"
    solve_config: Puzzle.SolveConfig
    params: Any
    current: Current
    states: Puzzle.State
    filled: jax.Array


@base_dataclass(static_fields=SEARCH_RESULT_STATIC_FIELDS + ("estimated_successors",))
class DeferredSearchResult(SearchResult):
    """
    Search result whose priority queue holds `DeferredEdge` values (deferred expansion).

    Attributes:
        estimated_successors (int): Successors one expansion contributes, i.e.
                `action_size` minus the parent for reversible puzzles. Only used to
                scale the generated-state metric.
    """

    estimated_successors: int

    @staticmethod
    @partial(
        jax.jit,
        static_argnums=(0, 1, 2, 3, 4),
        static_argnames=("expansion_margin", "is_reversible"),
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
        is_reversible: bool = False,
    ) -> "DeferredSearchResult":
        """
        Creates a deferred search result; see `SearchResult._build` for the
        shared arguments.

        Args:
            is_reversible (bool): Whether one of the `action_size` children of an
                expansion is its own parent, which the generated-state metric discounts.
        """
        return SearchResult._build(
            partial(
                DeferredSearchResult,
                estimated_successors=action_size - 1 if is_reversible else action_size,
            ),
            DeferredEdge,
            statecls,
            batch_size,
            max_nodes,
            action_size,
            expansion_margin,
            min_pop,
            seed,
            emit_workload_signature,
        )

    @property
    def generated_size(self) -> jax.Array:
        """Number of states the search generated.

        Deferred expansion only inserts the nodes it pops and processes, so hash usage
        counts *expansions*; scale it by the estimated successor count to keep the
        metric comparable with eager expansion. Use `hashtable.size` directly
        wherever hash occupancy itself is meant.
        """
        return self.hashtable.size * self.estimated_successors

    def pop_full_with_actions(
        search_result,
        puzzle: Puzzle,
        solve_config: Puzzle.SolveConfig,
        use_heuristic: bool = False,
        is_backward: bool = False,
    ) -> tuple["DeferredSearchResult", Current, Puzzle.State, jax.Array]:
        """
        Removes and returns the minimum elements from the priority queue while maintaining
        the heap property. This function handles batched operations efficiently,
        respecting `expansion_margin` to control search width without losing nodes.

        Each popped (S, A) edge is applied to generate S' inside the refill loop, and
        S' is deduplicated there, so the returned batch contains only unique S'
        states; this prevents batch starvation in highly reversible environments.

        Args:
            search_result (DeferredSearchResult): The current search state
            puzzle (Puzzle): The puzzle instance
            solve_config (Puzzle.SolveConfig): Configuration for the puzzle

        Returns:
            tuple: Contains:
                - Updated DeferredSearchResult
                - A batch of the best values to be processed (Current)
                - The materialized states of that batch
                - A boolean mask indicating which entries in the batch are valid
        """

        def _expand_and_filter(key, val):
            """Helper to expand nodes, lookup in hashtable, and filter unoptimal ones."""
            filled = jnp.isfinite(key)
            parent_states = search_result.get_state(val.parent.hashidx)
            parent_actions = val.parent.action  # [batch_size]
            # A cheaper path to the parent may have been found since enqueue.
            parent_costs = search_result.get_cost(val.parent.hashidx)

            if is_backward:
                # In bidirectional deferred search, backward expansion stores action indices
                # that refer to the i-th inverse neighbour. Child generation must therefore
                # use inverse neighbours and gather by action index.
                if puzzle.is_reversible:
                    inv_map = puzzle.inverse_action_map  # [action_size]
                    inv_actions = inv_map[parent_actions.astype(jnp.int32)]
                    # Use batched_get_actions for efficient O(batch) expansion
                    current_states, ncosts = puzzle.batched_get_actions(
                        solve_config, parent_states, inv_actions, filled
                    )
                else:
                    all_inv_neighbors, all_inv_costs = puzzle.batched_get_inverse_neighbours(
                        solve_config, parent_states, filled
                    )  # [action, batch, ...], [action, batch]

                    parent_actions_i32 = parent_actions.astype(jnp.int32)
                    batch_indices = jnp.arange(parent_actions_i32.shape[0], dtype=jnp.int32)
                    current_states = all_inv_neighbors[parent_actions_i32, batch_indices]
                    ncosts = all_inv_costs[parent_actions_i32, batch_indices]
            else:
                current_states, ncosts = puzzle.batched_get_actions(
                    solve_config, parent_states, parent_actions, filled
                )  # [batch_size]

            current_costs = (parent_costs + ncosts).astype(KEY_DTYPE)
            current_dists = (val.dist if use_heuristic else (val.dist - ncosts)).astype(KEY_DTYPE)

            # Optimization: deduplicate before lookup to avoid redundant hash lookups.
            unique_mask = xnp.unique_mask(current_states, current_costs, filled)
            current_hash_idxs, found, current_lookup = search_result.hashtable.resolve_parallel(
                current_states, unique_mask
            )
            lookup_delta = jnp.sum(unique_mask).astype(jnp.int32)
            found_delta = jnp.sum(jnp.logical_and(found, unique_mask)).astype(jnp.int32)

            old_costs = search_result.get_cost(current_hash_idxs)
            # Only consider nodes that are either:
            # 1. Not found in the hash table (new nodes), or
            # 2. Found but have better cost than existing
            better_cost_mask = jnp.less(current_costs, old_costs)
            optimal_mask = unique_mask & (jnp.logical_or(~found, better_cost_mask))

            # Mask unoptimal keys with infinity
            filtered_key = jnp.where(optimal_mask, key, jnp.inf)

            return (
                current_states,
                current_costs,
                current_dists,
                filtered_key,
                current_lookup,
                lookup_delta,
                found_delta,
            )

        batch_size = search_result.batch_size
        stack_size = batch_size * 2

        def _pop_and_refill_queue(
            queue: BGPQ,
            *,
            limit_by_focal_bound: bool,
            allow_wave_advance: jax.Array,
            remaining_cap: jax.Array,
        ):
            queue, min_key, min_val = queue.delete_mins()
            delete_calls0 = jnp.array(1, dtype=jnp.int32)
            (
                current_states,
                current_costs,
                current_dists,
                min_key,
                current_lookup,
                lookup_delta0,
                found_delta0,
            ) = _expand_and_filter(min_key, min_val)
            popped0 = jnp.sum(jnp.isfinite(min_key)).astype(jnp.int32)

            buffer_key = jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE)
            buffer_val = DeferredEdge.default((batch_size,))

            def _cond(state):
                q, _, _, _, key, _, _, _, _, _, _, _, _ = state
                return should_continue_queue_refill(
                    search_result,
                    q,
                    key,
                    limit_by_focal_bound=limit_by_focal_bound,
                    allow_wave_advance=allow_wave_advance,
                    remaining_cap=remaining_cap,
                )

            def _body(state):
                (
                    q,
                    cur_states,
                    costs,
                    dists,
                    key,
                    val,
                    _,
                    _,
                    delete_calls,
                    popped_total,
                    lookup,
                    ht_lookup_delta,
                    ht_found_delta,
                ) = state
                q, new_key, new_val = q.delete_mins()
                (
                    new_states,
                    new_costs,
                    new_dists,
                    new_key,
                    new_lookup,
                    l_delta,
                    f_delta,
                ) = _expand_and_filter(new_key, new_val)
                new_popped = jnp.sum(jnp.isfinite(new_key)).astype(jnp.int32)

                stack_states = xnp.concatenate((cur_states, new_states))
                stack_costs = jnp.concatenate((costs, new_costs))
                stack_dists = jnp.concatenate((dists, new_dists))
                stack_key = jnp.concatenate((key, new_key))
                stack_val = xnp.concatenate((val, new_val))
                stack_lookup = jax.tree.map(
                    lambda a, b: jnp.concatenate([a, b]), lookup, new_lookup
                )

                stack_filled = jnp.isfinite(stack_key)
                unique_mask = xnp.unique_mask(stack_states, stack_costs, stack_filled)
                stack_key = jnp.where(unique_mask, stack_key, jnp.inf)

                sorted_key, sorted_idx = jax.lax.sort_key_val(stack_key, jnp.arange(stack_size))
                sorted_val = stack_val[sorted_idx]
                sorted_states = stack_states[sorted_idx]
                sorted_costs = stack_costs[sorted_idx]
                sorted_dists = stack_dists[sorted_idx]
                sorted_lookup = jax.tree.map(lambda a: a[sorted_idx], stack_lookup)

                return (
                    q,
                    sorted_states[:batch_size],
                    sorted_costs[:batch_size],
                    sorted_dists[:batch_size],
                    sorted_key[:batch_size],
                    sorted_val[:batch_size],
                    sorted_key[batch_size:],
                    sorted_val[batch_size:],
                    delete_calls + jnp.array(1, dtype=jnp.int32),
                    popped_total + new_popped,
                    jax.tree.map(lambda a: a[:batch_size], sorted_lookup),
                    ht_lookup_delta + l_delta,
                    ht_found_delta + f_delta,
                )

            (
                queue,
                out_states,
                out_costs,
                out_dists,
                out_key,
                out_val,
                overflow_keys,
                overflow_vals,
                delete_calls,
                popped_total,
                out_lookup,
                ht_lookup_delta,
                ht_found_delta,
            ) = jax.lax.while_loop(
                _cond,
                _body,
                (
                    queue,
                    current_states,
                    current_costs,
                    current_dists,
                    min_key,
                    min_val,
                    buffer_key,
                    buffer_val,
                    delete_calls0,
                    popped0,
                    current_lookup,
                    lookup_delta0,
                    found_delta0,
                ),
            )
            queue = reinsert_refill_overflow(queue, overflow_keys, overflow_vals, delete_calls)
            return (
                queue,
                out_states,
                out_costs,
                out_dists,
                out_key,
                out_val,
                delete_calls,
                popped_total,
                out_lookup,
                ht_lookup_delta,
                ht_found_delta,
            )

        false_bool = jnp.array(False, dtype=jnp.bool_)
        if search_result.fixed_batch_pop:
            (
                next_queue,
                final_states,
                final_costs,
                final_dists,
                final_key,
                final_val,
                delete_calls,
                popped_total,
                final_lookup,
                ht_lookup_delta,
                ht_found_delta,
            ) = _pop_and_refill_queue(
                search_result.priority_queue,
                limit_by_focal_bound=False,
                allow_wave_advance=false_bool,
                remaining_cap=jnp.array(batch_size, dtype=jnp.int32),
            )
            search_result.priority_queue = next_queue
            final_process_mask = jnp.isfinite(final_key)
        else:
            assert search_result.focal_queue is not None
            zero_i32 = jnp.array(0, dtype=jnp.int32)
            empty_key = jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE)
            default_states = type(search_result.hashtable.table).default((batch_size,))
            default_costs = jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE)
            default_dists = jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE)
            default_val = DeferredEdge.default((batch_size,))
            default_lookup = ResolvedHashSlots.default((batch_size,))

            # 1. Pop from FOCAL when non-empty.
            def _pop_focal(_, carry):
                fq, _, _, _, _, _, d_calls, p_total, _, l_sum, f_sum = carry
                (
                    fq,
                    f_states,
                    f_costs,
                    f_dists,
                    f_key,
                    f_val,
                    f_del,
                    f_pop,
                    f_lookup,
                    f_l,
                    f_f,
                ) = _pop_and_refill_queue(
                    fq,
                    limit_by_focal_bound=False,
                    allow_wave_advance=false_bool,
                    remaining_cap=jnp.array(batch_size, dtype=jnp.int32),
                )
                return (
                    fq,
                    f_states,
                    f_costs,
                    f_dists,
                    f_key,
                    f_val,
                    d_calls + f_del,
                    p_total + f_pop,
                    f_lookup,
                    l_sum + f_l,
                    f_sum + f_f,
                )

            (
                focal_queue,
                focal_states,
                focal_costs,
                focal_dists,
                focal_key,
                focal_val,
                delete_calls,
                popped_total,
                focal_lookup,
                ht_lookup_delta,
                ht_found_delta,
            ) = jax.lax.fori_loop(
                0,
                (search_result.focal_queue.size > 0).astype(jnp.int32),
                _pop_focal,
                (
                    search_result.focal_queue,
                    default_states,
                    default_costs,
                    default_dists,
                    empty_key,
                    default_val,
                    zero_i32,
                    zero_i32,
                    default_lookup,
                    zero_i32,
                    zero_i32,
                ),
            )
            search_result.focal_queue = focal_queue

            focal_filled = jnp.isfinite(focal_key)
            focal_count, need_promote = should_promote_from_open(search_result, focal_filled)

            # 2. When FOCAL drained, promote the active/next wave from OPEN.
            def _promote_from_open(_, carry):
                (
                    open_q,
                    cur_bound,
                    cur_states,
                    cur_costs,
                    cur_dists,
                    cur_val,
                    cur_mask,
                    d_calls,
                    p_total,
                    cur_lookup,
                    l_sum,
                    f_sum,
                ) = carry
                rem_cap = jnp.array(batch_size, dtype=jnp.int32) - focal_count
                (
                    open_q,
                    o_states,
                    o_costs,
                    o_dists,
                    o_key,
                    o_val,
                    o_del,
                    o_pop,
                    o_lookup,
                    o_l,
                    o_f,
                ) = _pop_and_refill_queue(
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

                (
                    (m_states, m_costs, m_dists, m_val, m_lookup),
                    m_mask,
                ) = merge_masked_batches(
                    cur_mask,
                    (cur_states, cur_costs, cur_dists, cur_val, cur_lookup),
                    promoted,
                    (o_states, o_costs, o_dists, o_val, o_lookup),
                    (default_states, default_costs, default_dists, default_val, default_lookup),
                )
                # Deduplicate across FOCAL + promoted OPEN before committing slots.
                m_mask = xnp.unique_mask(m_states, m_costs, m_mask)
                return (
                    open_q,
                    next_bound,
                    m_states,
                    m_costs,
                    m_dists,
                    m_val,
                    m_mask,
                    d_calls + o_del,
                    p_total + o_pop,
                    m_lookup,
                    l_sum + o_l,
                    f_sum + o_f,
                )

            (
                next_open_q,
                next_bound,
                final_states,
                final_costs,
                final_dists,
                final_val,
                final_process_mask,
                delete_calls,
                popped_total,
                final_lookup,
                ht_lookup_delta,
                ht_found_delta,
            ) = jax.lax.fori_loop(
                0,
                need_promote.astype(jnp.int32),
                _promote_from_open,
                (
                    search_result.priority_queue,
                    search_result.focal_bound,
                    focal_states,
                    focal_costs,
                    focal_dists,
                    focal_val,
                    focal_filled,
                    delete_calls,
                    popped_total,
                    focal_lookup,
                    ht_lookup_delta,
                    ht_found_delta,
                ),
            )
            search_result.priority_queue = next_open_q
            search_result.focal_bound = next_bound

        final_parents = final_val.parent
        search_result = record_pq_pop(search_result, final_process_mask, delete_calls, popped_total)
        final_costs = jnp.where(final_process_mask, final_costs, jnp.inf)

        # The table has not changed since expansion. Reuse the resolved slots;
        # the allocator still arbitrates conflicts among this final batch's misses.
        (
            search_result.hashtable,
            inserted_mask,
            _,
            hash_idx,
        ) = search_result.hashtable.parallel_insert_resolved(
            final_states, final_lookup, final_process_mask
        )

        def _update_ht_counters(sr: "DeferredSearchResult"):
            return replace(
                sr,
                xtr_ht_lookup=sr.xtr_ht_lookup + ht_lookup_delta,
                xtr_ht_found=sr.xtr_ht_found + ht_found_delta,
                xtr_ht_inserted=sr.xtr_ht_inserted + jnp.sum(inserted_mask).astype(jnp.int32),
            )

        search_result = jax.lax.cond(
            search_result.xtr_enabled,
            _update_ht_counters,
            lambda sr: sr,
            search_result,
        )

        final_currents = Current(hashidx=hash_idx, cost=final_costs)

        # The merge loop deduplicated final_states, so each
        # selected hash index appears once: masked scatter without first-true-wins.
        search_result.cost = xnp.update_on_condition(
            search_result.cost,
            hash_idx.index,
            final_process_mask,
            final_costs,
            unique_indices=True,
        )
        search_result.dist = xnp.update_on_condition(
            search_result.dist,
            hash_idx.index,
            final_process_mask,
            final_dists,
            unique_indices=True,
        )
        search_result.parent = xnp.update_on_condition(
            search_result.parent,
            hash_idx.index,
            final_process_mask,
            final_parents,
            unique_indices=True,
        )
        search_result.pop_generation = xnp.update_on_condition(
            search_result.pop_generation,
            hash_idx.index,
            final_process_mask,
            search_result.pop_count,
            unique_indices=True,
        )
        search_result.pop_count += 1

        # Compact valid entries to a contiguous prefix so prefix-slicing evaluators
        # (variable_batch_switcher in qstar/astar_d) never drop valid states when
        # refill did not run and in-place filtering left holes in final_process_mask.
        default_currents = Current(
            hashidx=HashIdx.default((batch_size,)),
            cost=jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE),
        )
        (packed_currents, packed_states), packed_mask = pack_active_prefix(
            final_process_mask,
            (final_currents, final_states),
            (default_currents, type(final_states).default((batch_size,))),
        )
        return search_result, packed_currents, packed_states, packed_mask


def init_deferred_loop_state(
    puzzle: Puzzle,
    search_result: DeferredSearchResult,
    solve_config: Puzzle.SolveConfig,
    start: Puzzle.State,
    params: Any,
    sr_batch_size: int,
):
    hash_idx = insert_start(search_result, start)
    costs = jnp.zeros((sr_batch_size,), dtype=KEY_DTYPE)
    states = xnp.pad(start, (0, sr_batch_size - 1))
    hash_idxs = xnp.pad(hash_idx, (0, sr_batch_size - 1))
    filled = jnp.zeros(sr_batch_size, dtype=jnp.bool_).at[0].set(True)

    return LoopStateWithStates(
        search_result=search_result,
        solve_config=solve_config,
        params=params,
        current=Current(hashidx=hash_idxs, cost=costs),
        states=states,
        filled=filled,
    )


def deferred_loop_condition(puzzle: Puzzle, loop_state: LoopStateWithStates):
    return search_continues(
        puzzle,
        loop_state.search_result,
        loop_state.solve_config,
        loop_state.states,
        loop_state.filled,
    )


def build_deferred_loop_body(
    puzzle: Puzzle,
    look_ahead_pruning: bool,
    cost_weight: float,
    eval_fn: Callable,  # Returns neighbour_keys, unweighted_keys, dists, optimal_mask
    use_heuristic: bool = False,
):
    def loop_body(loop_state: LoopStateWithStates):
        search_result = loop_state.search_result
        solve_config = loop_state.solve_config
        params = loop_state.params
        cost = loop_state.current.cost
        hash_idx = loop_state.current.hashidx
        filled = loop_state.filled
        states = loop_state.states

        action_size = search_result.action_size
        sr_batch_size = search_result.batch_size
        flat_size = action_size * sr_batch_size
        idx_tiles = xnp.tile(hash_idx, (action_size, 1))  # [action_size, batch_size, ...]
        action = jnp.tile(
            jnp.arange(action_size, dtype=ACTION_DTYPE)[:, jnp.newaxis],
            (1, sr_batch_size),
        )  # [n_neighbours, batch_size]
        costs = jnp.tile(cost[jnp.newaxis, :], (action_size, 1))  # [action_size, batch_size]
        filled_tiles = jnp.tile(
            filled[jnp.newaxis, :], (action_size, 1)
        )  # [action_size, batch_size]

        # Inject standard computations, delegate to eval_fn for Q-value / Heuristic specific logic
        neighbour_keys, unweighted_keys, dists, optimal_mask = eval_fn(
            puzzle,
            search_result,
            solve_config,
            params,
            states,
            costs,
            filled_tiles,
            filled,
            look_ahead_pruning,
            cost_weight,
        )

        vals_matrix = DeferredEdge(
            parent=Parent(hashidx=idx_tiles, action=action),
            dist=dists,
        )

        if search_result.fixed_batch_pop:
            flattened_vals = vals_matrix.flatten()
            flattened_neighbour_keys = jnp.where(
                optimal_mask.flatten(), neighbour_keys.flatten(), jnp.inf
            )

            # Sort to keep best candidates
            sorted_key, sorted_idx = jax.lax.sort_key_val(
                flattened_neighbour_keys, jnp.arange(flat_size)
            )
            sorted_vals = flattened_vals[sorted_idx]
            optimal_mask_sorted = optimal_mask.flatten()[sorted_idx]

            neighbour_keys_out = sorted_key.reshape(action_size, sr_batch_size)
            vals_out = sorted_vals.reshape((action_size, sr_batch_size))
            optimal_mask_out = optimal_mask_sorted.reshape(action_size, sr_batch_size)

            # The global sort put every finite key first, so the rows holding
            # candidates are a prefix: one multi-row insert of those rows.
            search_result = insert_priority_queue_batches(
                search_result,
                neighbour_keys_out,
                vals_out,
                optimal_mask_out,
                presorted=True,
                prefix_rows=True,
            )
        else:
            search_result = insert_focal_batches(
                search_result,
                neighbour_keys,
                unweighted_keys,
                vals_matrix,
                optimal_mask,
            )
        search_result, min_val, next_states, next_filled = search_result.pop_full_with_actions(
            puzzle=puzzle, solve_config=solve_config, use_heuristic=use_heuristic
        )

        return LoopStateWithStates(
            search_result=search_result,
            solve_config=solve_config,
            params=params,
            current=min_val,
            states=next_states,
            filled=next_filled,
        )

    return loop_body
