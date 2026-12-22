"""
Deferred expansion core (A*-D, Q*).

A deferred search queues each (parent, action) edge with a score derived from the
parent and generates the successor only when the edge is popped, so its priority
queue holds `DeferredEdge` entries. Shared buffers and queue helpers live in
`common.py`.
"""

from dataclasses import replace
from functools import partial
from typing import Annotated, Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import FieldDescriptor, HashIdx, Xtructurable, base_dataclass

from JAxtar.annotate import ACTION_DTYPE, KEY_DTYPE
from JAxtar.search_build_spec import SearchBuildSpec
from JAxtar.stars.common import (
    SEARCH_RESULT_STATIC_FIELDS,
    Current,
    Parent,
    SearchResult,
    insert_priority_queue_batches,
    insert_start,
    record_pq_pop,
    reinsert_refill_overflow,
    resolve_min_expand_states,
    search_continues,
    select_best_solved_idx,
    select_expansion_batch,
    should_continue_refill,
)

DeferredEvaluator = Callable[
    [
        Puzzle,
        "DeferredSearchResult",
        Puzzle.SolveConfig,
        Any,
        Puzzle.State,
        jax.Array,  # Parent costs per action
        jax.Array,  # Filled mask per action
        jax.Array,  # Filled parents
        bool,
        float,
    ],
    tuple[jax.Array, jax.Array, jax.Array],
]


class _CandidateCosts(NamedTuple):
    """Representative rows and their cost history in the current direction."""

    unique: jax.Array
    found: jax.Array
    previous: jax.Array

    def improving_mask(self, costs: jax.Array) -> jax.Array:
        """Check actual path costs after Q adjustment or a fresh pop lookup."""
        cheaper = jnp.less(costs, self.previous)
        return self.unique & jnp.logical_or(~self.found, cheaper)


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

    def evaluate_edges(
        self,
        puzzle: Puzzle,
        eval_fn: DeferredEvaluator,
        look_ahead_pruning: bool,
        cost_weight: float,
    ) -> tuple[DeferredEdge, jax.Array, jax.Array]:
        """Pair flat action-major edges with the evaluator's priorities and selection.

        The evaluator scores (action, batch) rows and may return a flat mask.
        Queue keys must stay separate from distances adjusted for previously seen states.
        """
        action_size = self.search_result.action_size
        repeats = (action_size, 1)
        indices = xnp.tile(self.current.hashidx, repeats)
        actions = jnp.tile(
            jnp.arange(action_size, dtype=ACTION_DTYPE)[:, jnp.newaxis],
            (1, self.search_result.batch_size),
        )
        keys, dists, mask = eval_fn(
            puzzle,
            self.search_result,
            self.solve_config,
            self.params,
            self.states,
            jnp.tile(self.current.cost[jnp.newaxis, :], repeats),
            jnp.tile(self.filled[jnp.newaxis, :], repeats),
            self.filled,
            look_ahead_pruning,
            cost_weight,
        )
        edges = DeferredEdge(
            parent=Parent(hashidx=indices.flatten(), action=actions.flatten()),
            dist=dists.flatten(),
        )
        return edges, keys, mask  # The two loops trace key and mask flattening in different orders.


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
        static_argnums=(0, 1, 2, 3, 4, 5),
        static_argnames=(
            "statecls",
            "batch_size",
            "max_nodes",
            "action_size",
            "expansion_margin",
            "min_expand_states",
            "is_reversible",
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
            min_expand_states,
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

    def lookup_representatives(
        self, states: Puzzle.State, scores: jax.Array, filled: jax.Array
    ) -> tuple[HashIdx, _CandidateCosts]:
        """Rank flat look-ahead rows by score, which may include a Q tie-break."""
        unique = xnp.unique_mask(states, scores, filled)
        indices, found = self.hashtable.lookup_parallel(states, unique, assume_unique=True)
        return indices, _CandidateCosts(unique, found, self.get_cost(indices))

    def select_lookahead(
        self, states: Puzzle.State, costs: jax.Array, filled: jax.Array
    ) -> tuple[HashIdx, jax.Array, jax.Array]:
        """Return indices, table hits and eligible rows before heuristic evaluation."""
        indices, history = self.lookup_representatives(states, costs, filled)
        # Cost-ranked evaluators trace the miss check before the cost comparison.
        eligible = history.unique & jnp.logical_or(
            ~history.found, jnp.less(costs, history.previous)
        )
        return indices, history.found, eligible

    def insert_edges(
        self, edges: DeferredEdge, *, flat_keys: jax.Array, flat_mask: jax.Array
    ) -> "DeferredSearchResult":
        """Queue flat edges in priority order, preserving action-major order on ties."""
        # Selected keys can be infinite. Keep the evaluator's mask for workload counters.
        keys, (edges, mask) = xnp.sort_by_key(
            jnp.where(flat_mask, flat_keys, jnp.inf),
            (edges, flat_mask),
            axis=0,
            stable=True,
        )
        # The global sort puts all finite keys in a prefix, including a partial last row.
        shape = (self.action_size, self.batch_size)
        return insert_priority_queue_batches(
            self,
            keys.reshape(shape),
            edges.reshape(shape),
            mask.reshape(shape),
            presorted=True,
            prefix_rows=True,
        )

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

        def _expand_and_filter(search_result, key, val):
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

            def _update_lookup(sr: "DeferredSearchResult"):
                return replace(
                    sr,
                    xtr_ht_lookup=sr.xtr_ht_lookup + jnp.sum(unique_mask).astype(jnp.int32),
                    xtr_ht_found=sr.xtr_ht_found
                    + jnp.sum(jnp.logical_and(found, unique_mask)).astype(jnp.int32),
                )

            search_result = jax.lax.cond(
                search_result.xtr_enabled,
                _update_lookup,
                lambda sr: sr,
                search_result,
            )

            history = _CandidateCosts(unique_mask, found, search_result.get_cost(current_hash_idxs))
            filtered_key = jnp.where(history.improving_mask(current_costs), key, jnp.inf)

            return (
                search_result,
                current_states,
                current_costs,
                current_dists,
                filtered_key,
                current_lookup,
            )

        # 1. Get an initial batch from the Priority Queue (PQ)
        search_result.priority_queue, min_key, min_val = search_result.priority_queue.delete_mins()
        delete_calls0 = jnp.array(1, dtype=jnp.int32)
        batch_size = search_result.batch_size
        stack_size = batch_size * 2

        # Initial expansion and filtering
        (
            search_result,
            current_states,
            current_costs,
            current_dists,
            min_key,
            current_lookup,
        ) = _expand_and_filter(search_result, min_key, min_val)
        popped0 = jnp.sum(jnp.isfinite(min_key)).astype(jnp.int32)

        # _expand_and_filter already selected at most one active representative per
        # state, and filtering by path cost can only remove representatives.

        # Initialize buffer for overflow (inf)
        buffer_key = jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE)
        buffer_val = DeferredEdge.default((batch_size,))

        # 2. Loop to fill the batch if it's not full of valid nodes
        def _cond(state):
            search_result, _, _, _, key, _, _, _, _, _, _ = state
            return should_continue_refill(search_result, key)

        def _body(state):
            (
                search_result,
                current_states,
                costs,
                dists,
                key,
                val,
                _,
                _,
                delete_calls,
                popped_total,
                lookup,
            ) = state

            # Pop new nodes from PQ
            (
                search_result.priority_queue,
                new_key,
                new_val,
            ) = search_result.priority_queue.delete_mins()

            # Expand and filter new nodes
            (
                search_result,
                new_states,
                new_costs,
                new_dists,
                new_key,
                new_lookup,
            ) = _expand_and_filter(search_result, new_key, new_val)
            new_popped = jnp.sum(jnp.isfinite(new_key)).astype(jnp.int32)

            # Merge with existing batch
            stack_states = xnp.concatenate((current_states, new_states))
            stack_costs = jnp.concatenate((costs, new_costs))
            stack_dists = jnp.concatenate((dists, new_dists))
            stack_key = jnp.concatenate((key, new_key))
            stack_val = xnp.concatenate((val, new_val))
            # Refill never writes the table. Move lookup results with their states.
            stack_lookup = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), lookup, new_lookup)

            # Deduplicate across the entire stack (old + new)
            stack_filled = jnp.isfinite(stack_key)
            unique_mask = xnp.unique_mask(stack_states, stack_costs, stack_filled)
            stack_key = jnp.where(unique_mask, stack_key, jnp.inf)

            # Sort to keep best candidates
            sorted_key, sorted_idx = jax.lax.sort_key_val(stack_key, jnp.arange(stack_size))
            sorted_val = stack_val[sorted_idx]
            sorted_states = stack_states[sorted_idx]
            sorted_costs = stack_costs[sorted_idx]
            sorted_dists = stack_dists[sorted_idx]
            # Only the kept prefix will be committed to this table.
            sorted_lookup = jax.tree.map(lambda a: a[sorted_idx], stack_lookup)

            # Split back into current batch and overflow buffer
            return (
                search_result,
                sorted_states[:batch_size],
                sorted_costs[:batch_size],
                sorted_dists[:batch_size],
                sorted_key[:batch_size],
                sorted_val[:batch_size],
                sorted_key[batch_size:],  # New buffer (overflow)
                sorted_val[batch_size:],  # New buffer val
                delete_calls + jnp.array(1, dtype=jnp.int32),
                popped_total + new_popped,
                jax.tree.map(lambda a: a[:batch_size], sorted_lookup),
            )

        # Run the loop until we have a full batch of the best available nodes
        (
            search_result,
            final_states,
            final_costs,
            final_dists,
            final_key,
            final_val,
            overflow_keys,
            overflow_vals,
            delete_calls,
            popped_total,
            final_lookup,
        ) = jax.lax.while_loop(
            _cond,
            _body,
            (
                search_result,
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
            ),
        )

        final_parents = final_val.parent

        search_result.priority_queue = reinsert_refill_overflow(
            search_result.priority_queue, overflow_keys, overflow_vals, delete_calls
        )

        next_queue, selected_mask = select_expansion_batch(
            search_result.priority_queue,
            final_key,
            final_val,
            expansion_margin=search_result.expansion_margin,
            min_expand_states=search_result.min_expand_states,
            fixed_batch_pop=search_result.fixed_batch_pop,
        )

        search_result = record_pq_pop(search_result, selected_mask, delete_calls, popped_total)

        search_result.priority_queue = next_queue

        # The table has not changed since expansion. Reuse the resolved slots;
        # the allocator still arbitrates conflicts among this final batch's misses.
        (
            search_result.hashtable,
            inserted_mask,
            final_process_mask,
            hash_idx,
        ) = search_result.hashtable.parallel_insert_resolved(
            final_states, final_lookup, selected_mask
        )

        def _update_inserted(sr: "DeferredSearchResult"):
            return replace(
                sr, xtr_ht_inserted=sr.xtr_ht_inserted + jnp.sum(inserted_mask).astype(jnp.int32)
            )

        search_result = jax.lax.cond(
            search_result.xtr_enabled,
            _update_inserted,
            lambda sr: sr,
            search_result,
        )

        final_costs = jnp.where(final_process_mask, final_costs, jnp.inf)
        final_currents = Current(hashidx=hash_idx, cost=final_costs)

        # The merge loop deduplicated final_states, so each
        # selected hash index appears once: masked scatter without first-true-wins.
        (
            search_result.cost,
            search_result.dist,
            search_result.parent,
            search_result.pop_generation,
        ) = xnp.update_on_condition(
            (
                search_result.cost,
                search_result.dist,
                search_result.parent,
                search_result.pop_generation,
            ),
            hash_idx.index,
            final_process_mask,
            (
                final_costs,
                final_dists,
                final_parents,
                search_result.pop_count,
            ),
            unique_indices=True,
        )
        search_result.pop_count += 1

        # Compact valid entries to a contiguous prefix so prefix-slicing evaluators
        # (variable_batch_switcher in qstar/astar_d) never drop valid states when
        # refill did not run and in-place filtering left holes in final_process_mask.
        default_current = Current(
            hashidx=HashIdx.default(),
            cost=jnp.asarray(jnp.inf, dtype=KEY_DTYPE),
        )
        (packed_currents, packed_states), packed_count = xnp.compact(
            (final_currents, final_states),
            final_process_mask,
            fill_value=(default_current, None),
        )
        packed_mask = jnp.arange(batch_size, dtype=jnp.int32) < packed_count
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


def build_deferred_search(
    puzzle: Puzzle, batch_size: int, max_nodes: int, spec: SearchBuildSpec
) -> Callable[..., DeferredSearchResult]:
    """Bind the single-direction search limits without retaining the warmup inputs."""
    statecls = puzzle.State
    action_size = puzzle.action_size
    min_expand_states = resolve_min_expand_states(batch_size, action_size, puzzle.is_reversible)
    expansion_margin = spec.expansion_margin
    emit_workload_signature = spec.emit_workload_signature
    loop_condition = partial(deferred_loop_condition, puzzle)

    def run_search(
        solve_config: Puzzle.SolveConfig,
        start: Puzzle.State,
        loop_body: Callable[[LoopStateWithStates], LoopStateWithStates],
        prepare_parameters: Callable[..., Any],
        kwargs: dict[str, Any],
    ) -> DeferredSearchResult:
        result = DeferredSearchResult.build(
            statecls,
            batch_size,
            max_nodes,
            action_size,
            expansion_margin=expansion_margin,
            min_expand_states=min_expand_states,
            emit_workload_signature=emit_workload_signature,
            is_reversible=puzzle.is_reversible,
        )
        initial = init_deferred_loop_state(
            puzzle,
            result,
            solve_config,
            start,
            prepare_parameters(solve_config, **kwargs),
            result.batch_size,
        )
        final = jax.lax.while_loop(loop_condition, loop_body, initial)
        solved = jnp.logical_and(puzzle.batched_is_solved(solve_config, final.states), final.filled)
        result = final.search_result
        result.solved = solved.any()
        result.solved_idx = select_best_solved_idx(final.current, solved)
        return result

    return run_search


def build_deferred_loop_body(
    puzzle: Puzzle,
    look_ahead_pruning: bool,
    cost_weight: float,
    eval_fn: DeferredEvaluator,
    use_heuristic: bool = False,
):
    def loop_body(loop_state: LoopStateWithStates) -> LoopStateWithStates:
        edges, keys, mask = loop_state.evaluate_edges(
            puzzle, eval_fn, look_ahead_pruning, cost_weight
        )
        search_result = loop_state.search_result.insert_edges(
            edges, flat_mask=mask.flatten(), flat_keys=keys.flatten()
        )
        search_result, min_val, next_states, next_filled = search_result.pop_full_with_actions(
            puzzle=puzzle, solve_config=loop_state.solve_config, use_heuristic=use_heuristic
        )

        return LoopStateWithStates(
            search_result=search_result,
            solve_config=loop_state.solve_config,
            params=loop_state.params,
            current=min_val,
            states=next_states,
            filled=next_filled,
        )

    return loop_body
