from dataclasses import replace
from typing import Any, Callable

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle

from heuristic.heuristic_base import Heuristic
from JAxtar.annotate import ACTION_DTYPE, KEY_DTYPE, MIN_EVAL_BATCH_SIZE
from JAxtar.search_build_spec import (
    DEFAULT_SEARCH_BUILD_SPEC,
    SearchBuildSpec,
    _require_no_workload_signature,
)
from JAxtar.id_stars.id_frontier import (
    IDFrontier,
    IDNodeBatch,
    build_flat_children,
    validate_non_backtracking_steps,
)
from JAxtar.id_stars.search_base import (
    FrontierExpansion,
    FrontierSelector,
    IDLoopState,
    apply_standard_deduplication,
    build_id_initializer,
    build_inner_cond,
    build_outer_loop,
    finalize_builder,
)
from JAxtar.utils.array_ops import safe_weighted_f
from JAxtar.utils.batch_switcher import build_eval_radices, variable_batch_switcher_builder
from JAxtar.utils.chunked_eval import build_masked_evaluator


def _id_astar_frontier_builder(
    heuristic: Heuristic, evaluate: Callable[[Any, Any, jax.Array], jax.Array], cost_weight: float
) -> Callable[..., tuple[Any, FrontierSelector]]:
    def generate_frontier(*, h_params: Any, **kwargs) -> tuple[Any, FrontierSelector]:
        def select(expansion: FrontierExpansion) -> IDFrontier:
            valid = expansion.eligible_mask()
            flat_h = evaluate(h_params, expansion.children.state, valid)
            flat_f = safe_weighted_f(
                cost_weight, expansion.children.cost, flat_h, valid, dtype=KEY_DTYPE
            )
            return expansion.select(flat_f, valid)

        return h_params, select

    def prepare_frontier(solve_config: Puzzle.SolveConfig, **kwargs):
        # Bind h_params here so duplicate keywords still fail before the first expansion.
        return generate_frontier(
            h_params=heuristic.prepare_heuristic_parameters(solve_config, **kwargs), **kwargs
        )

    return prepare_frontier


def _id_astar_loop_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    cost_weight: float = 1.0,
    non_backtracking_steps: int = 0,
    max_path_len: int = 256,
    bound_step: float = 0.0,
):
    action_size = puzzle.action_size
    flat_size = action_size * batch_size
    empty_trail_flat = puzzle.State.default((flat_size, 0))
    non_backtracking_steps = validate_non_backtracking_steps(non_backtracking_steps)
    trail_indices = jnp.arange(non_backtracking_steps, dtype=jnp.int32)
    action_ids = jnp.arange(action_size, dtype=jnp.int32)

    effective_max = flat_size
    if puzzle.is_reversible and non_backtracking_steps > 0 and action_size >= 2:
        effective_max = (action_size - 1) * batch_size
    preferred_cap = heuristic.preferred_eval_batch_size
    if preferred_cap is None:
        init_switcher = variable_batch_switcher_builder(
            heuristic.batched_distance,
            max_batch_size=batch_size,
            min_batch_size=MIN_EVAL_BATCH_SIZE,
            pad_value=jnp.inf,
            direct_eval=True,
        )
    else:
        # Reuse the smallest radix already compiled by _chunked_heuristic_eval so the
        # one-shot frontier seed never traces extra network batch shapes.
        shared_radix = build_eval_radices(
            flat_size,
            preferred_batch_size=preferred_cap,
            min_batch_size=min(MIN_EVAL_BATCH_SIZE, flat_size),
            effective_max_size=effective_max,
        )[0][-1]
        if batch_size >= shared_radix:
            init_switcher = variable_batch_switcher_builder(
                heuristic.batched_distance,
                max_batch_size=batch_size,
                min_batch_size=shared_radix,
                pad_value=jnp.inf,
                preferred_batch_size=shared_radix,
                direct_eval=False,
            )
        else:

            def init_switcher(params, states, filled):
                padded_states = xnp.pad(states[:batch_size], (0, shared_radix - batch_size))
                vals = jnp.asarray(heuristic.batched_distance(params, padded_states))[:batch_size]
                return jnp.where(filled[:batch_size], vals, jnp.inf)

    _chunked_heuristic_eval = build_masked_evaluator(
        heuristic.batched_distance,
        flat_size=flat_size,
        preferred_batch_size=preferred_cap,
        effective_max_size=effective_max,
        clamp_negative=True,
    )
    init_loop_state = build_id_initializer(
        puzzle,
        batch_size=batch_size,
        max_nodes=max_nodes,
        max_path_len=max_path_len,
        cost_weight=cost_weight,
        non_backtracking_steps=non_backtracking_steps,
        prepare_frontier=_id_astar_frontier_builder(
            heuristic, _chunked_heuristic_eval, cost_weight
        ),
        eval_fn=init_switcher,
    )

    inner_cond = build_inner_cond()

    def inner_body(loop_state: IDLoopState):
        sr = loop_state.search_result
        solve_config = loop_state.solve_config
        params = loop_state.params

        (
            sr,
            sr_solved,
            any_solved,
            parents,
            parent_costs,
            parent_depths,
            parent_trails,
            parent_traces,
            valid_mask,
            neighbours,
            step_costs,
        ) = sr.prepare_for_expansion(puzzle, solve_config, batch_size)

        (
            flat_neighbours,
            flat_g,
            flat_depth,
            flat_trail,
            flat_valid,
        ) = build_flat_children(
            neighbours,
            step_costs,
            parent_costs,
            parent_depths,
            parents,
            parent_trails,
            action_size,
            batch_size,
            flat_size,
            non_backtracking_steps,
            empty_trail_flat,
            valid_mask,
        )
        flat_parent_trace = jnp.tile(parent_traces, action_size)
        flat_action = jnp.repeat(action_ids.astype(ACTION_DTYPE), batch_size)

        flat_valid = jnp.logical_and(flat_valid, flat_depth <= max_path_len)

        # --- Optimization: Deduplication ---
        flat_valid = apply_standard_deduplication(
            flat_neighbours,
            flat_g,
            flat_valid,
            parents,
            parent_trails,
            parent_depths,
            non_backtracking_steps,
            action_size,
            flat_size,
            trail_indices,
            batch_size,
        )

        # ----------------------------------------------------

        # Heuristic Evaluation (No Caching - Re-compute Always)
        # build_masked_evaluator already clamps values to >= 0.
        flat_h = _chunked_heuristic_eval(params, flat_neighbours, flat_valid)
        flat_f = safe_weighted_f(cost_weight, flat_g, flat_h, flat_valid, dtype=KEY_DTYPE)

        flat_batch = IDNodeBatch(
            state=flat_neighbours,
            cost=flat_g,
            depth=flat_depth,
            trail=flat_trail,
            parent_trace=flat_parent_trace,
            action=flat_action,
        )

        # Unconditional masked push instead of lax.cond: the conditional forces
        # XLA pass-through copies of the whole packed stack store (299MB per
        # iteration at 1e6 nodes) plus a host predicate sync, while an all-False
        # mask makes expand_and_push a bit-exact no-op (scatter drops every row,
        # next_bound takes min with inf, ptr/count advance by zero).
        push_valid = jnp.logical_and(flat_valid, jnp.logical_not(any_solved))
        return_sr = sr_solved.expand_and_push(
            flat_batch, flat_f, push_valid, update_next_bound=True
        )

        return replace(loop_state, search_result=return_sr)

    outer_cond, outer_body = build_outer_loop(inner_cond, inner_body, bound_step)

    return init_loop_state, outer_cond, outer_body


def id_astar_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    spec: SearchBuildSpec = DEFAULT_SEARCH_BUILD_SPEC,
    *,
    non_backtracking_steps: int = 1,
    max_path_len: int | None = None,
):
    _require_no_workload_signature(spec)
    max_path_len = spec.max_path_len if max_path_len is None else max_path_len
    init_loop, cond, body = _id_astar_loop_builder(
        puzzle,
        heuristic,
        batch_size,
        max_nodes,
        spec.cost_weight,
        non_backtracking_steps=non_backtracking_steps,
        max_path_len=max_path_len,
        bound_step=spec.bound_step,
    )

    return finalize_builder(
        puzzle,
        init_loop,
        cond,
        body,
        name="ID-A*",
        show_compile_time=spec.show_compile_time,
        warmup_inputs=spec.warmup_inputs,
    )
