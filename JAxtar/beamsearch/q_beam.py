import jax
import jax.numpy as jnp
from puxle import Puzzle

from JAxtar.utils.jax_compile import compile_search_builder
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
from JAxtar.utils.array_ops import safe_weighted_f
from JAxtar.utils.batch_switcher import variable_batch_switcher_builder
from qfunction.q_base import QFunction


def _qbeam_loop_builder(
    puzzle: Puzzle,
    q_fn: QFunction,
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
    preferred_cap = q_fn.preferred_eval_batch_size
    variable_q_batch_switcher = variable_batch_switcher_builder(
        q_fn.batched_q_value,
        max_batch_size=beam_width,
        min_batch_size=MIN_EVAL_BATCH_SIZE,
        pad_value=jnp.inf,
        preferred_batch_size=preferred_cap,
        direct_eval=preferred_cap is None,
    )

    if non_backtracking_steps < 0:
        raise ValueError("non_backtracking_steps must be non-negative")
    non_backtracking_steps = int(non_backtracking_steps)

    def init_loop_state(solve_config: Puzzle.SolveConfig, start: Puzzle.State):
        result = BeamSearchResult.build(
            statecls,
            beam_width,
            max_depth,
            action_size,
        )
        q_parameters = q_fn.prepare_q_parameters(solve_config)

        result = result.seed_start(start, jnp.array(0, dtype=KEY_DTYPE))

        return BeamSearchLoopState(
            search_result=result,
            solve_config=solve_config,
            params=q_parameters,
        )

    loop_condition = build_beam_loop_condition(puzzle)

    def loop_body(loop_state: BeamSearchLoopState):
        search_result = loop_state.search_result
        children = loop_state.expand(puzzle)

        # Q(s,a) = h(s') + c(s,a), so h(s') = Q(s,a) - c(s,a).
        parent_q = variable_q_batch_switcher(
            loop_state.params, search_result.beam, children.parent_valid
        )
        q_vals = (
            jnp.where(children.valid, parent_q.T.astype(KEY_DTYPE), jnp.inf)
            - children.transition_costs
        ).astype(KEY_DTYPE)

        scores = safe_weighted_f(
            cost_weight, children.costs, q_vals, children.valid, dtype=KEY_DTYPE
        )

        flat_count = children.valid.size
        flat_states = children.states.reshape((flat_count,))
        flat_cost = children.costs.reshape((flat_count,))
        flat_q = q_vals.reshape((flat_count,))
        flat_scores = scores.reshape((flat_count,))
        flat_valid = search_result.filter_children(
            flat_states,
            children.valid.reshape(flat_count),
            flat_key=flat_scores,
            lookback=non_backtracking_steps,
        )
        # Keep selected rows prefix-contiguous for the next parent evaluation.
        flat_scores = jnp.where(flat_valid, flat_scores, jnp.inf)

        return loop_state.select_and_advance(
            flat_states=flat_states,
            flat_costs=flat_cost,
            flat_dists=flat_q,
            flat_scores=flat_scores,
            flat_valid=flat_valid,
            expansion_margin=expansion_margin,
        )

    return init_loop_state, loop_condition, loop_body


def qbeam_builder(
    puzzle: Puzzle,
    q_fn: QFunction,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    spec: SearchBuildSpec = DEFAULT_SEARCH_BUILD_SPEC,
    *,
    non_backtracking_steps: int = 3,
):
    """Construct a batched Q*-style beam search solver without hash tables."""
    _require_no_workload_signature(spec)

    (
        init_loop_state,
        loop_condition,
        loop_body,
    ) = _qbeam_loop_builder(
        puzzle,
        q_fn,
        batch_size,
        max_nodes,
        spec.expansion_margin,
        spec.cost_weight,
        non_backtracking_steps,
    )

    def qbeam(
        solve_config: Puzzle.SolveConfig,
        start: Puzzle.State,
    ) -> BeamSearchResult:
        loop_state = init_loop_state(solve_config, start)
        loop_state = jax.lax.while_loop(loop_condition, loop_body, loop_state)
        search_result = loop_state.search_result
        return finalize_beam_result(puzzle, solve_config, search_result)

    return compile_search_builder(qbeam, puzzle, spec.show_compile_time, spec.warmup_inputs)


__all__ = ["qbeam_builder"]
