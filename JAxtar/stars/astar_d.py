from typing import Any

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle

from JAxtar.utils.jax_compile import compile_search_builder
from heuristic.heuristic_base import Heuristic
from JAxtar.annotate import KEY_DTYPE, MIN_EVAL_BATCH_SIZE
from JAxtar.search_build_spec import DEFAULT_SEARCH_BUILD_SPEC, SearchBuildSpec
from JAxtar.stars.common import resolve_min_expand_states, select_best_solved_idx
from JAxtar.stars.search_base_deferred import (
    DeferredSearchResult,
    LoopStateWithStates,
    deferred_loop_condition,
    build_deferred_loop_body,
    init_deferred_loop_state,
)
from JAxtar.utils.batch_switcher import variable_batch_switcher_builder
from JAxtar.utils.chunked_eval import build_masked_evaluator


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

    min_expand_states = resolve_min_expand_states(batch_size, action_size, puzzle.is_reversible)
    preferred_cap = heuristic.preferred_eval_batch_size
    if look_ahead_pruning:
        effective_max = (
            (action_size - 1) * batch_size
            if puzzle.is_reversible and action_size >= 2
            else action_size * batch_size
        )
        masked_heuristic_eval = build_masked_evaluator(
            heuristic.batched_distance,
            flat_size=action_size * batch_size,
            preferred_batch_size=preferred_cap,
            effective_max_size=effective_max,
            clamp_negative=True,
        )
        variable_heuristic_batch_switcher = None
    else:
        masked_heuristic_eval = None
        variable_heuristic_batch_switcher = variable_batch_switcher_builder(
            heuristic.batched_distance,
            max_batch_size=batch_size,
            min_batch_size=MIN_EVAL_BATCH_SIZE,
            pad_value=jnp.inf,
            preferred_batch_size=preferred_cap,
            direct_eval=preferred_cap is None,
        )

    def init_loop_state(solve_config: Puzzle.SolveConfig, start: Puzzle.State, **kwargs):
        search_result = DeferredSearchResult.build(
            statecls,
            batch_size,
            max_nodes,
            action_size,
            expansion_margin=expansion_margin,
            min_expand_states=min_expand_states,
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

            assert masked_heuristic_eval is not None
            computed_heuristic_vals = masked_heuristic_eval(
                params, flat_states, flat_need_compute
            ).reshape(action_size, sr_batch_size)

            heuristic_vals = jnp.where(
                found_reshaped,
                old_dists,
                computed_heuristic_vals,
            )
            heuristic_vals = jnp.where(filled_tiles, heuristic_vals, jnp.inf).astype(KEY_DTYPE)

            neighbour_keys = (cost_weight * look_a_head_costs + heuristic_vals).astype(KEY_DTYPE)
        else:
            assert variable_heuristic_batch_switcher is not None
            heuristic_vals = variable_heuristic_batch_switcher(params, states, filled)
            heuristic_vals = jnp.where(filled, heuristic_vals, jnp.inf)
            heuristic_vals = jnp.tile(heuristic_vals[jnp.newaxis, :], (action_size, 1)).astype(
                KEY_DTYPE
            )

            optimal_mask = flattened_filled_tiles.reshape(action_size, sr_batch_size)
            neighbour_keys = (cost_weight * costs + heuristic_vals).astype(KEY_DTYPE)

        return neighbour_keys, heuristic_vals, optimal_mask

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
    Builds and returns a JAX-accelerated A* with deferred insertion (A* deferred).

    By default (``look_ahead_pruning=True``), expanding a state generates its neighbours,
    prunes duplicates and already-visited states against the hash table, evaluates
    heuristics on surviving new neighbours, and queues compact ``(parent, action)`` edges
    into the priority queue while deferring hash-table insertion until an edge is popped.
    Disabling ``look_ahead_pruning`` recovers canonical parent-scored A* deferred, which
    delays child generation and heuristic evaluation until pop.

    Args:
        puzzle: Puzzle instance that defines the problem space and operations.
        heuristic: Heuristic instance that provides state evaluation.
        batch_size: Number of states to process in parallel (default: 1024).
        max_nodes: Maximum number of nodes to explore before terminating (default: 1e6).
        spec: Shared build-time tuning knobs for search construction.
        look_ahead_pruning: Enables neighbour look-ahead pruning and child-scored queueing
            (default: True). Set to False to recover canonical parent-scored A* deferred
            when transition cost outweighs queue pressure.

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
