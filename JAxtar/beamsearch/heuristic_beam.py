from typing import Any

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle

from JAxtar.utils.jax_compile import compile_search_builder
from heuristic.heuristic_base import Heuristic
from JAxtar.annotate import KEY_DTYPE, MIN_EVAL_BATCH_SIZE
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
)
from JAxtar.utils.batch_switcher import build_eval_radices
from JAxtar.utils.array_ops import safe_weighted_f
from JAxtar.utils.chunked_eval import build_masked_evaluator


def _heuristic_beam_loop_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    expansion_margin: float = jnp.inf,
    cost_weight: float = 1.0 - 1e-6,
    non_backtracking_steps: int = 3,
):

    statecls = puzzle.State
    action_size = puzzle.action_size
    beam_width = batch_size
    expansion_margin = float(expansion_margin)
    max_depth = max(1, (max_nodes + beam_width - 1) // beam_width)
    preferred_cap = heuristic.preferred_eval_batch_size
    flat_eval_size = action_size * beam_width
    effective_max = (
        (action_size - 1) * beam_width
        if puzzle.is_reversible and non_backtracking_steps > 0 and action_size >= 2
        else flat_eval_size
    )
    masked_heuristic_eval = build_masked_evaluator(
        heuristic.batched_distance,
        flat_size=flat_eval_size,
        preferred_batch_size=preferred_cap,
        effective_max_size=effective_max,
        clamp_negative=False,
    )
    init_eval_batch = (
        1
        if preferred_cap is None
        else build_eval_radices(
            flat_eval_size,
            preferred_batch_size=preferred_cap,
            min_batch_size=min(MIN_EVAL_BATCH_SIZE, flat_eval_size),
            effective_max_size=effective_max,
        )[0][-1]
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
        # Reuse the smallest compiled radix for neural models so startup never traces
        # an extra batch-1 copy of the network.
        init_states = (
            result.beam[:init_eval_batch]
            if beam_width >= init_eval_batch
            else xnp.pad(result.beam[:1], (0, init_eval_batch - 1))
        )
        start_dist = heuristic.batched_distance(heuristic_parameters, init_states).astype(
            KEY_DTYPE
        )[0]
        result = result.seed_start(start, start_dist)
        return BeamSearchLoopState(
            search_result=result,
            solve_config=solve_config,
            params=heuristic_parameters,
        )

    loop_condition = build_beam_loop_condition(puzzle)

    def loop_body(loop_state: BeamSearchLoopState):
        search_result = loop_state.search_result
        children = loop_state.expand(puzzle)
        child_shape = children.valid.shape
        flat_count = children.valid.size
        flat_states = children.states.reshape((flat_count,))
        child_valid = search_result.filter_children(
            flat_states,
            children.valid,
            flat_key=children.costs.reshape(flat_count),
            lookback=non_backtracking_steps,
        )
        child_costs = jnp.where(child_valid, children.costs, jnp.inf)

        parent_matrix = jnp.broadcast_to(
            jnp.arange(search_result.beam_width, dtype=jnp.int32), child_shape
        )

        dists = masked_heuristic_eval(
            loop_state.params,
            flat_states,
            child_valid.reshape(flat_count),
        ).reshape(child_shape)

        scores = safe_weighted_f(cost_weight, child_costs, dists, child_valid, dtype=KEY_DTYPE)

        return loop_state.select_and_advance(
            flat_states=children.states.reshape((flat_count,)),
            flat_costs=child_costs.reshape((flat_count,)),
            flat_dists=dists.reshape((flat_count,)),
            flat_scores=scores.reshape((flat_count,)),
            flat_valid=child_valid.reshape((flat_count,)),
            flat_parents=parent_matrix.reshape((flat_count,)),
            expansion_margin=expansion_margin,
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
        spec.expansion_margin,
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
