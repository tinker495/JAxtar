from typing import Any, Callable

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle

from heuristic.heuristic_base import Heuristic
from JAxtar.annotate import KEY_DTYPE, MIN_EVAL_BATCH_SIZE
from JAxtar.search_build_spec import (
    DEFAULT_SEARCH_BUILD_SPEC,
    SearchBuildSpec,
    _require_no_workload_signature,
)
from JAxtar.id_stars.id_frontier import IDFrontier
from JAxtar.id_stars.search_base import (
    DFSExpansion,
    DFSLoopBuilder,
    FrontierExpansion,
    FrontierSelector,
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
    dfs = DFSLoopBuilder(puzzle, batch_size, non_backtracking_steps)

    effective_max = dfs.flat_size
    if puzzle.is_reversible and dfs.non_backtracking_steps > 0 and dfs.action_size >= 2:
        effective_max = (dfs.action_size - 1) * batch_size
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
            dfs.flat_size,
            preferred_batch_size=preferred_cap,
            min_batch_size=min(MIN_EVAL_BATCH_SIZE, dfs.flat_size),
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
        flat_size=dfs.flat_size,
        preferred_batch_size=preferred_cap,
        effective_max_size=effective_max,
        clamp_negative=True,
    )

    def score(params: Any, expansion: DFSExpansion) -> tuple[jax.Array, jax.Array]:
        valid = expansion.eligible_mask()
        children = expansion.children
        distances = _chunked_heuristic_eval(params, children.state, valid)
        return safe_weighted_f(cost_weight, children.cost, distances, valid, dtype=KEY_DTYPE), valid

    return dfs.build(
        max_nodes=max_nodes,
        max_path_len=max_path_len,
        cost_weight=cost_weight,
        bound_step=bound_step,
        score=score,
        prepare_frontier=_id_astar_frontier_builder(
            heuristic, _chunked_heuristic_eval, cost_weight
        ),
        eval_fn=init_switcher,
    )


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
