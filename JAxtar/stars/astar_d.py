from typing import Any

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle

from helpers.jax_compile import compile_search_builder
from heuristic.heuristic_base import Heuristic
from JAxtar.annotate import KEY_DTYPE, MIN_BATCH_SIZE
from JAxtar.search_build_spec import DEFAULT_SEARCH_BUILD_SPEC, SearchBuildSpec
from JAxtar.stars.common import resolve_min_pop, select_best_solved_idx
from JAxtar.stars.search_base_deferred import (
    DeferredSearchResult,
    LoopStateWithStates,
    deferred_loop_condition,
    build_deferred_loop_body,
    init_deferred_loop_state,
)
from JAxtar.utils.batch_switcher import variable_batch_switcher_builder
from JAxtar.utils.chunked_eval import chunked_masked_eval


def _astar_d_loop_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    expansion_margin: float = jnp.inf,
    cost_weight: float = 1.0 - 1e-6,
    look_ahead_pruning: bool = True,
    emit_workload_signature: bool = False,
):
    statecls = puzzle.State
    action_size = puzzle.action_size

    variable_heuristic_batch_switcher = variable_batch_switcher_builder(
        heuristic.batched_distance,
        max_batch_size=batch_size,
        min_batch_size=MIN_BATCH_SIZE,
        pad_value=jnp.inf,
    )
    base_min_pop = min(batch_size, MIN_BATCH_SIZE)
    if look_ahead_pruning:
        estimated_successors = max(1, action_size - int(puzzle.is_reversible))
        base_min_pop = (base_min_pop + estimated_successors - 1) // estimated_successors
    min_pop = resolve_min_pop(base_min_pop, expansion_margin)

    def init_loop_state(solve_config: Puzzle.SolveConfig, start: Puzzle.State, **kwargs):
        search_result = DeferredSearchResult.build(
            statecls,
            batch_size,
            max_nodes,
            action_size,
            expansion_margin=expansion_margin,
            min_pop=min_pop,
            emit_workload_signature=emit_workload_signature,
            is_reversible=puzzle.is_reversible,
        )
        heuristic_parameters = heuristic.prepare_heuristic_parameters(solve_config, **kwargs)
        return init_deferred_loop_state(
            puzzle,
            search_result,
            solve_config,
            start,
            heuristic_parameters,
            search_result.batch_size,
        )

    def loop_condition(loop_state: LoopStateWithStates):
        return deferred_loop_condition(puzzle, loop_state)

    def eval_fn(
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
    ):
        action_size = search_result.action_size
        sr_batch_size = search_result.batch_size
        flattened_filled_tiles = filled_tiles.flatten()

        if look_ahead_pruning:
            neighbour_look_a_head, ncosts = puzzle.batched_get_neighbours(
                solve_config, states, filled
            )
            look_a_head_costs = costs + ncosts

            flattened_neighbour_look_head = neighbour_look_a_head.flatten()
            flattened_look_a_head_costs = look_a_head_costs.flatten()

            unique_mask = xnp.unique_mask(
                flattened_neighbour_look_head,
                flattened_look_a_head_costs,
                flattened_filled_tiles,
            )
            current_hash_idxs, found = search_result.hashtable.lookup_parallel(
                flattened_neighbour_look_head,
                unique_mask,
                assume_unique=True,
            )

            old_costs = search_result.get_cost(current_hash_idxs)

            optimal_mask = unique_mask & jnp.logical_or(
                ~found, jnp.less(flattened_look_a_head_costs, old_costs)
            )

            found_reshaped = found.reshape(action_size, sr_batch_size)
            optimal_mask_reshaped = optimal_mask.reshape(action_size, sr_batch_size)
            old_dists = search_result.get_dist(current_hash_idxs).reshape(
                action_size, sr_batch_size
            )

            need_compute = optimal_mask_reshaped & ~found_reshaped

            flat_states = neighbour_look_a_head.flatten()
            flat_need_compute = need_compute.flatten()

            computed_heuristic_vals = chunked_masked_eval(
                lambda s, m: variable_heuristic_batch_switcher(params, s, m),
                flat_states,
                flat_need_compute,
                action_size,
                sr_batch_size,
            ).reshape(action_size, sr_batch_size)

            heuristic_vals = jnp.where(
                found_reshaped,
                old_dists,
                computed_heuristic_vals,
            )
            heuristic_vals = jnp.where(filled_tiles, heuristic_vals, jnp.inf).astype(KEY_DTYPE)

            neighbour_keys = (cost_weight * look_a_head_costs + heuristic_vals).astype(KEY_DTYPE)
            unweighted_keys = (look_a_head_costs + heuristic_vals).astype(KEY_DTYPE)
        else:
            heuristic_vals = variable_heuristic_batch_switcher(params, states, filled)
            heuristic_vals = jnp.where(filled, heuristic_vals, jnp.inf)
            heuristic_vals = jnp.tile(heuristic_vals[jnp.newaxis, :], (action_size, 1)).astype(
                KEY_DTYPE
            )

            optimal_mask = flattened_filled_tiles.reshape(action_size, sr_batch_size)
            neighbour_keys = (cost_weight * costs + heuristic_vals).astype(KEY_DTYPE)
            unweighted_keys = (costs + heuristic_vals).astype(KEY_DTYPE)

        return neighbour_keys, unweighted_keys, heuristic_vals, optimal_mask

    loop_body = build_deferred_loop_body(
        puzzle, look_ahead_pruning, cost_weight, eval_fn, use_heuristic=True
    )

    return init_loop_state, loop_condition, loop_body


def astar_d_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    spec: SearchBuildSpec = DEFAULT_SEARCH_BUILD_SPEC,
    *,
    look_ahead_pruning: bool = True,
):
    """
    Builds and returns a JAX-accelerated A* with deferred node evaluation (A* deferred).

    In standard A*, when a node is expanded, all its children are generated and their heuristics
    are evaluated immediately to calculate f(n) = g(n) + h(n) for insertion into the open list.

    In A* deferred, we delay the generation and heuristic evaluation of children. Instead,
    when a node is expanded, we insert its potential *actions* (edges) into the priority queue,
    using the *parent's* f-value (or similar) as the priority.
    Only when an action is popped from the queue do we actually generate the child state
    and evaluate its heuristic (if it becomes a parent for the next step).

    This approach is beneficial when:
    1. The heuristic calculation is expensive.
    2. The branching factor is large (avoids evaluating children that are never explored).
    3. We want to maximize batch efficiency in JAX by keeping the pipeline uniform.

    Args:
        puzzle: Puzzle instance that defines the problem space and operations.
        heuristic: Heuristic instance that provides state evaluation.
        batch_size: Number of states to process in parallel (default: 1024).
        max_nodes: Maximum number of nodes to explore before terminating (default: 1e6).
        spec: Shared build-time tuning knobs for search construction.
        look_ahead_pruning: Enables neighbour look-ahead pruning (default: True). Disable
            to recover canonical A* deferred behaviour when simulator cost outweighs queue
            pressure.

    Returns:
        A function that performs A* with deferred search given a start state and solve configuration.
    """

    init_loop_state, loop_condition, loop_body = _astar_d_loop_builder(
        puzzle,
        heuristic,
        batch_size,
        max_nodes,
        spec.expansion_margin,
        spec.cost_weight,
        look_ahead_pruning,
        spec.emit_workload_signature,
    )

    def astar_d(
        solve_config: Puzzle.SolveConfig,
        start: Puzzle.State,
        **kwargs: Any,
    ) -> DeferredSearchResult:
        """
        astar_d is the implementation of the A* with deferred search algorithm.
        """
        loop_state = init_loop_state(solve_config, start, **kwargs)
        loop_state = jax.lax.while_loop(loop_condition, loop_body, loop_state)
        search_result = loop_state.search_result
        current = loop_state.current
        states = loop_state.states
        filled = loop_state.filled
        solved = puzzle.batched_is_solved(solve_config, states)
        solved = jnp.logical_and(solved, filled)
        search_result.solved = solved.any()
        search_result.solved_idx = select_best_solved_idx(current, solved)
        return search_result

    return compile_search_builder(astar_d, puzzle, spec.show_compile_time, spec.warmup_inputs)
