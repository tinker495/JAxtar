"""
Iterative Deepening Q* (ID-Q*) Search Implementation
"""

from typing import Any

import jax
import jax.numpy as jnp
from puxle import Puzzle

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
from JAxtar.utils.batch_switcher import variable_batch_switcher_builder
from qfunction.q_base import QFunction


def _masked_q_values(values: jax.Array, valid: jax.Array) -> jax.Array:
    values = values.astype(KEY_DTYPE)
    return jnp.maximum(0.0, jnp.where(valid[:, None], values, jnp.inf))


def _id_qstar_loop_builder(
    puzzle: Puzzle,
    q_fn: QFunction,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    cost_weight: float = 1.0,
    non_backtracking_steps: int = 0,
    max_path_len: int = 256,
    bound_step: float = 0.0,
):
    dfs = DFSLoopBuilder(puzzle, batch_size, non_backtracking_steps)

    def build_parent_switcher():
        preferred_cap = q_fn.preferred_eval_batch_size
        return variable_batch_switcher_builder(
            q_fn.batched_q_value,
            max_batch_size=batch_size,
            min_batch_size=MIN_EVAL_BATCH_SIZE,
            pad_value=jnp.inf,
            preferred_batch_size=preferred_cap,
            direct_eval=preferred_cap is None,
        )

    # Keep the batch-size ladder local to each loop's captured constants.
    variable_q_parent_switcher = build_parent_switcher()
    frontier_q = build_parent_switcher()

    def _min_q(q_params, states, valid_mask):
        return jnp.min(
            _masked_q_values(variable_q_parent_switcher(q_params, states, valid_mask), valid_mask),
            axis=-1,
        )

    def prepare_frontier(
        solve_config: Puzzle.SolveConfig, **kwargs
    ) -> tuple[Any, FrontierSelector]:
        params = q_fn.prepare_q_parameters(solve_config, **kwargs)

        def select(expansion: FrontierExpansion) -> IDFrontier:
            rows = expansion.rows
            values = frontier_q(params, rows.parent_states, rows.parent_valid)
            scores = rows.weighted_scores(cost_weight, _masked_q_values(values, rows.parent_valid))
            return expansion.select(scores, expansion.eligible_mask())

        return params, select

    def score(params: Any, expansion: DFSExpansion) -> tuple[jax.Array, jax.Array]:
        rows = expansion.rows
        values = variable_q_parent_switcher(params, rows.parent_states, rows.parent_valid)
        scores = rows.weighted_scores(cost_weight, _masked_q_values(values, rows.parent_valid))
        return scores, expansion.eligible_mask()

    return dfs.build(
        max_nodes=max_nodes,
        max_path_len=max_path_len,
        cost_weight=cost_weight,
        bound_step=bound_step,
        score=score,
        prepare_frontier=prepare_frontier,
        eval_fn=_min_q,
    )


def id_qstar_builder(
    puzzle: Puzzle,
    q_fn: QFunction,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    spec: SearchBuildSpec = DEFAULT_SEARCH_BUILD_SPEC,
    *,
    non_backtracking_steps: int = 1,
    max_path_len: int | None = None,
):
    _require_no_workload_signature(spec)
    max_path_len = spec.max_path_len if max_path_len is None else max_path_len
    init_loop, cond, body = _id_qstar_loop_builder(
        puzzle,
        q_fn,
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
        name="ID-Q*",
        show_compile_time=spec.show_compile_time,
        warmup_inputs=spec.warmup_inputs,
    )
