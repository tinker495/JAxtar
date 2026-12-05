from typing import Any

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle

from helpers.jax_compile import compile_search_builder
from heuristic.heuristic_base import Heuristic
from JAxtar.annotate import ACTION_DTYPE, KEY_DTYPE, MIN_BATCH_SIZE
from JAxtar.search_build_spec import (
    DEFAULT_SEARCH_BUILD_SPEC,
    SearchBuildSpec,
    _require_no_workload_signature,
)
from JAxtar.beamsearch.search_base import (
    BeamSearchLoopState,
    BeamSearchResult,
    build_beam_loop_condition,
    finalize_beam_result,
    non_backtracking_mask,
    select_beam,
)
from JAxtar.utils.batch_switcher import variable_batch_switcher_builder
from JAxtar.utils.chunked_eval import chunked_masked_eval


def _heuristic_beam_loop_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    pop_ratio: float = jnp.inf,
    cost_weight: float = 1.0 - 1e-6,
    non_backtracking_steps: int = 3,
):

    statecls = puzzle.State
    action_size = puzzle.action_size
    beam_width = batch_size
    denom = max(1, action_size // 2)
    min_keep = max(1, beam_width // denom)
    pop_ratio = float(pop_ratio)
    max_depth = max(1, (max_nodes + beam_width - 1) // beam_width)
    variable_heuristic_batch_switcher = variable_batch_switcher_builder(
        heuristic.batched_distance,
        max_batch_size=beam_width,
        min_batch_size=MIN_BATCH_SIZE,
        pad_value=jnp.inf,
    )

    if non_backtracking_steps < 0:
        raise ValueError("non_backtracking_steps must be non-negative")
    non_backtracking_steps = int(non_backtracking_steps)

    def init_loop_state(solve_config: Puzzle.SolveConfig, start: Puzzle.State, **kwargs):
        result = BeamSearchResult.build(
            statecls,
            beam_width,
            max_depth,
            action_size,
        )
        heuristic_parameters = heuristic.prepare_heuristic_parameters(solve_config, **kwargs)

        result.beam = result.beam.at[0].set(start)
        init_filled = jnp.zeros(beam_width, dtype=jnp.bool_).at[0].set(True)
        start_dist = variable_heuristic_batch_switcher(
            heuristic_parameters, result.beam, init_filled
        ).astype(KEY_DTYPE)[0]
        start_score = start_dist.astype(KEY_DTYPE)
        result = result.seed_start(start, start_dist, start_score)
        return BeamSearchLoopState(
            search_result=result,
            solve_config=solve_config,
            params=heuristic_parameters,
        )

    loop_condition = build_beam_loop_condition(puzzle)

    def loop_body(loop_state: BeamSearchLoopState):
        search_result = loop_state.search_result
        solve_config = loop_state.solve_config
        heuristic_parameters = loop_state.params
        filled_mask = search_result.filled_mask()
        beam_states = search_result.beam
        sr_beam_width = search_result.beam_width
        sr_action_size = search_result.action_size
        child_shape = (sr_action_size, sr_beam_width)
        flat_count = sr_action_size * sr_beam_width

        neighbours, transition_cost = puzzle.batched_get_neighbours(
            solve_config, beam_states, filled_mask
        )

        base_costs = search_result.cost
        child_costs = (base_costs[jnp.newaxis, :] + transition_cost).astype(KEY_DTYPE)
        child_valid = jnp.logical_and(filled_mask[jnp.newaxis, :], jnp.isfinite(child_costs))
        child_costs = jnp.where(child_valid, child_costs, jnp.inf)

        flat_states = neighbours.reshape((flat_count,))
        flat_cost = child_costs.reshape((flat_count,))
        flat_valid = child_valid.reshape((flat_count,))

        child_valid = jnp.logical_and(
            child_valid,
            xnp.unique_mask(flat_states, key=flat_cost, filled=flat_valid).reshape(child_shape),
        )

        if non_backtracking_steps:
            parent_trace_matrix = jnp.broadcast_to(
                search_result.active_trace[jnp.newaxis, :], child_shape
            )
            flat_parent_trace = parent_trace_matrix.reshape(flat_count)
            allowed_mask = non_backtracking_mask(
                flat_states,
                flat_parent_trace,
                search_result.trace_state,
                search_result.trace_parent,
                non_backtracking_steps,
            ).reshape(child_shape)
            child_valid = jnp.logical_and(child_valid, allowed_mask)

        child_costs = jnp.where(child_valid, child_costs, jnp.inf)

        parent_matrix = jnp.broadcast_to(
            jnp.arange(sr_beam_width, dtype=jnp.int32), (sr_action_size, sr_beam_width)
        )

        dists = chunked_masked_eval(
            lambda states, mask: variable_heuristic_batch_switcher(
                heuristic_parameters, states, mask
            ),
            flat_states,
            child_valid.reshape(flat_count),
            sr_action_size,
            sr_beam_width,
            clamp_negative=False,
        ).reshape(child_shape)

        scores = (cost_weight * child_costs + dists).astype(KEY_DTYPE)
        scores = jnp.where(child_valid, scores, jnp.inf)

        flat_states = neighbours.reshape((flat_count,))
        flat_cost = child_costs.reshape((flat_count,))
        flat_dist = dists.reshape((flat_count,))
        flat_scores = scores.reshape((flat_count,))
        flat_valid = child_valid.reshape((flat_count,))
        flat_parents = parent_matrix.reshape((flat_count,))

        selected_scores, selected_idx, keep_mask = select_beam(
            flat_scores,
            sr_beam_width,
            pop_ratio=pop_ratio,
            min_keep=min_keep,
        )

        selected_states = flat_states[selected_idx]
        selected_costs = flat_cost[selected_idx]
        selected_dists = flat_dist[selected_idx]
        selected_actions = (selected_idx // sr_beam_width).astype(ACTION_DTYPE)
        selected_parents = flat_parents[selected_idx]
        # Top-k selects distinct slots from children already deduplicated before evaluation.
        selected_valid = jnp.logical_and(keep_mask, flat_valid[selected_idx])

        selected_costs = jnp.where(selected_valid, selected_costs, jnp.inf)
        selected_dists = jnp.where(selected_valid, selected_dists, jnp.inf)
        selected_scores = jnp.where(selected_valid, selected_scores, jnp.inf)
        selected_actions = selected_actions.astype(ACTION_DTYPE)

        search_result = search_result.advance(
            selected_states,
            selected_costs,
            selected_dists,
            selected_scores,
            selected_actions,
            selected_parents,
            selected_valid,
        )

        # Keep the while_loop carry structure consistent with the input
        return BeamSearchLoopState(
            search_result=search_result,
            solve_config=solve_config,
            params=heuristic_parameters,
        )

    return init_loop_state, loop_condition, loop_body


def beam_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    spec: SearchBuildSpec = DEFAULT_SEARCH_BUILD_SPEC,
    *,
    non_backtracking_steps: int = 3,
):
    """Construct a batched heuristic beam-search solver."""
    _require_no_workload_signature(spec)

    init_loop_state, loop_condition, loop_body = _heuristic_beam_loop_builder(
        puzzle,
        heuristic,
        batch_size,
        max_nodes,
        spec.pop_ratio,
        spec.cost_weight,
        non_backtracking_steps,
    )

    def beam(
        solve_config: Puzzle.SolveConfig,
        start: Puzzle.State,
        **kwargs: Any,
    ) -> BeamSearchResult:
        loop_state = init_loop_state(solve_config, start, **kwargs)
        loop_state = jax.lax.while_loop(loop_condition, loop_body, loop_state)
        search_result = loop_state.search_result
        return finalize_beam_result(puzzle, solve_config, search_result)

    return compile_search_builder(beam, puzzle, spec.show_compile_time, spec.warmup_inputs)
