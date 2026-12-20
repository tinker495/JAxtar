"""
JAxtar Bidirectional A* Deferred Search Implementation

This module implements bidirectional A* with deferred heuristic evaluation.
Like A* deferred, heuristic evaluation is delayed until nodes are popped from
the priority queue, combined with bidirectional search for maximum efficiency.

Key Benefits:
- Reduced heuristic evaluations (only evaluated when popped)
- Bidirectional search reduces search space
- Efficient for expensive heuristics with large branching factors
"""

from functools import partial
from typing import Any

import chex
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
from JAxtar.bi_stars.bi_search_base import (
    BiDirectionalSearchResult,
    BiLoopStateWithStates,
    build_bi_search_result,
    common_bi_loop_condition,
    initialize_bi_loop_common,
    stamp_bi_solved_from_meeting,
    build_bi_deferred_expand_direction,
)
from JAxtar.stars.common import resolve_min_expand_states
from JAxtar.stars.search_base_deferred import DeferredSearchResult
from JAxtar.utils.array_ops import safe_weighted_f
from JAxtar.utils.batch_switcher import variable_batch_switcher_builder
from JAxtar.utils.chunked_eval import build_masked_evaluator


def _bi_astar_d_loop_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    expansion_margin: float = jnp.inf,
    cost_weight: float = 1.0 - 1e-6,
    look_ahead_pruning: bool = True,
    use_backward_heuristic: bool = True,
    backward_value_lookahead: bool = False,
    backward_value_lookahead_k: int | None = None,
    terminate_on_first_solution: bool = True,
):
    """
    Build the loop components for bidirectional A* deferred search.

    Args:
        puzzle: Puzzle instance
        heuristic: Heuristic instance (used for both directions)
        batch_size: Batch size for parallel processing
        max_nodes: Combined shared hash-table capacity for BOTH directions (forward and
            backward share one table; this is the total node budget, not per-direction)
        expansion_margin: Additive score margin above the best candidate in a batch
        cost_weight: Weight for path cost in f = cost_weight * g + h
        look_ahead_pruning: Enable look-ahead pruning optimization

    Returns:
        Tuple of (init_loop_state, loop_condition, loop_body) functions
    """
    statecls = puzzle.State
    action_size = puzzle.action_size
    min_expand_states = resolve_min_expand_states(batch_size, action_size, puzzle.is_reversible)
    preferred_cap = heuristic.preferred_eval_batch_size
    flat_size_total = action_size * batch_size

    effective_max = (
        (action_size - 1) * batch_size
        if puzzle.is_reversible and action_size >= 2
        else flat_size_total
    )
    masked_heuristic_eval = build_masked_evaluator(
        heuristic.batched_distance,
        flat_size=flat_size_total,
        preferred_batch_size=preferred_cap,
        effective_max_size=effective_max,
        clamp_negative=True,
    )
    variable_heuristic_batch_switcher = variable_batch_switcher_builder(
        heuristic.batched_distance,
        max_batch_size=batch_size,
        min_batch_size=MIN_EVAL_BATCH_SIZE,
        pad_value=jnp.inf,
        preferred_batch_size=preferred_cap,
        direct_eval=preferred_cap is None,
    )
    backup_k = (
        batch_size
        if backward_value_lookahead_k is None
        else min(int(backward_value_lookahead_k), batch_size, flat_size_total)
    )
    backup_switcher = (
        variable_heuristic_batch_switcher
        if backup_k == batch_size
        else variable_batch_switcher_builder(
            heuristic.batched_distance,
            max_batch_size=backup_k,
            min_batch_size=MIN_EVAL_BATCH_SIZE,
            pad_value=jnp.inf,
            preferred_batch_size=preferred_cap,
            direct_eval=preferred_cap is None,
        )
    )

    def init_loop_state(
        solve_config: Puzzle.SolveConfig,
        start: Puzzle.State,
        **kwargs: Any,
    ) -> BiLoopStateWithStates:
        """Initialize bidirectional deferred search from start and goal states."""

        bi_result: BiDirectionalSearchResult[DeferredSearchResult] = build_bi_search_result(
            partial(
                DeferredSearchResult.build,
                statecls,
                batch_size,
                max_nodes,
                action_size,
                expansion_margin,
                min_expand_states=min_expand_states,
                is_reversible=puzzle.is_reversible,
            ),
        )

        heuristic_params_forward = heuristic.prepare_heuristic_parameters(solve_config, **kwargs)
        inverse_solveconfig = puzzle.hindsight_transform(solve_config, start)

        if use_backward_heuristic:
            heuristic_params_backward = heuristic.prepare_heuristic_parameters(
                inverse_solveconfig, **kwargs
            )
        else:
            heuristic_params_backward = heuristic_params_forward

        if backward_value_lookahead:
            heuristic_params_backward = (heuristic_params_backward, solve_config)

        (
            fwd_filled,
            fwd_current,
            fwd_states,
            bwd_filled,
            bwd_current,
            bwd_states,
        ) = initialize_bi_loop_common(bi_result, puzzle, solve_config, start)

        return BiLoopStateWithStates(
            bi_result=bi_result,
            solve_config=solve_config,
            inverse_solveconfig=inverse_solveconfig,
            params_forward=heuristic_params_forward,
            params_backward=heuristic_params_backward,
            current_forward=fwd_current,
            current_backward=bwd_current,
            states_forward=fwd_states,
            states_backward=bwd_states,
            filled_forward=fwd_filled,
            filled_backward=bwd_filled,
        )

    def loop_condition(loop_state: BiLoopStateWithStates) -> chex.Array:
        """Check if search should continue."""
        return common_bi_loop_condition(
            loop_state.bi_result,
            loop_state.filled_forward,
            loop_state.filled_backward,
            loop_state.current_forward,
            loop_state.current_backward,
            cost_weight,
            terminate_on_first_solution,
        )

    def _build_eval_deferred_heuristic(
        get_neighbours_fn,
        *,
        use_heuristic: bool,
        enable_backward_value_lookahead: bool,
    ):
        def _eval_deferred_heuristic(
            puzzle: Puzzle,
            search_result: Any,
            solve_config: Puzzle.SolveConfig,
            params: Any,
            states: Puzzle.State,
            costs: chex.Array,
            filled_tiles: chex.Array,
            filled: chex.Array,
            look_ahead_pruning: bool,
            cost_weight: float,
        ) -> tuple[chex.Array, chex.Array, chex.Array]:
            if enable_backward_value_lookahead:
                # params is packed as (heuristic_params, forward_solve_config)
                heuristic_params, forward_solve_config = params
            else:
                heuristic_params = params
                forward_solve_config = None

            action_size = search_result.action_size
            sr_batch_size = search_result.batch_size
            flat_size = action_size * sr_batch_size
            flattened_filled_tiles = filled_tiles.flatten()

            if look_ahead_pruning:
                neighbour_look_a_head, ncosts = get_neighbours_fn(solve_config, states, filled)
                look_a_head_costs = (costs + ncosts).astype(KEY_DTYPE)

                flattened_neighbour_look_head = neighbour_look_a_head.flatten()
                flattened_look_a_head_costs = look_a_head_costs.flatten().astype(KEY_DTYPE)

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

                optimal_mask_flat = unique_mask & jnp.logical_or(
                    ~found, jnp.less(flattened_look_a_head_costs, old_costs)
                )
                optimal_mask = optimal_mask_flat.reshape(action_size, sr_batch_size)

                if use_heuristic:
                    old_dists = search_result.get_dist(current_hash_idxs).reshape(
                        action_size, sr_batch_size
                    )
                    # Reuse a stored heuristic only when THIS direction already
                    # evaluated the state. Under the shared table `found` also fires
                    # for states seen only by the opposite frontier, whose this-side
                    # dist is still +inf, so gate on a finite stored dist instead.
                    this_seen = jnp.isfinite(old_dists)

                    need_compute = optimal_mask & ~this_seen
                    flat_states = neighbour_look_a_head.flatten()
                    flat_need_compute = need_compute.flatten()

                    computed_heuristic_vals = masked_heuristic_eval(
                        heuristic_params, flat_states, flat_need_compute
                    ).reshape(action_size, sr_batch_size)

                    heuristic_vals = jnp.where(
                        this_seen,
                        old_dists,
                        computed_heuristic_vals,
                    )
                    heuristic_vals = jnp.where(filled_tiles, heuristic_vals, jnp.inf).astype(
                        KEY_DTYPE
                    )
                else:
                    heuristic_vals = jnp.zeros_like(look_a_head_costs, dtype=KEY_DTYPE)
                    heuristic_vals = jnp.where(filled_tiles, heuristic_vals, jnp.inf)

                if enable_backward_value_lookahead and use_heuristic:
                    base_keys = safe_weighted_f(
                        cost_weight,
                        look_a_head_costs,
                        heuristic_vals,
                        filled_tiles,
                        dtype=KEY_DTYPE,
                    )
                    flat_keys = base_keys.flatten()
                    masked_flat_keys = jnp.where(optimal_mask_flat, flat_keys, jnp.inf)

                    k = (
                        sr_batch_size
                        if backward_value_lookahead_k is None
                        else backward_value_lookahead_k
                    )
                    k = min(k, sr_batch_size, flat_size)
                    sel_keys, sel_idx = xnp.topk(
                        masked_flat_keys,
                        jnp.arange(flat_size, dtype=jnp.int32),
                        k,
                        axis=0,
                        largest=False,
                    )
                    sel_valid = jnp.isfinite(sel_keys)

                    sel_states = flattened_neighbour_look_head[sel_idx]
                    succ_states, succ_costs = puzzle.batched_get_neighbours(
                        forward_solve_config, sel_states, sel_valid
                    )

                    def _scan_backup(carry, inputs):
                        succ_slice, cost_slice = inputs
                        h_succ = backup_switcher(heuristic_params, succ_slice, sel_valid).astype(
                            KEY_DTYPE
                        )
                        q_est = h_succ + cost_slice.astype(KEY_DTYPE)
                        return carry, q_est

                    _, q_chunks = jax.lax.scan(_scan_backup, None, (succ_states, succ_costs))
                    v_sel = jnp.min(q_chunks, axis=0).astype(KEY_DTYPE)

                    heur_flat = heuristic_vals.flatten()
                    updated = jnp.where(sel_valid, v_sel, heur_flat[sel_idx])
                    heur_flat = heur_flat.at[sel_idx].set(updated)
                    heuristic_vals = heur_flat.reshape((action_size, sr_batch_size))

                neighbour_keys = safe_weighted_f(
                    cost_weight,
                    look_a_head_costs,
                    heuristic_vals,
                    filled_tiles,
                    dtype=KEY_DTYPE,
                )
            else:
                if use_heuristic:
                    heuristic_vals = variable_heuristic_batch_switcher(
                        heuristic_params, states, filled
                    )
                    heuristic_vals = jnp.where(filled, heuristic_vals, jnp.inf)
                    heuristic_vals = jnp.tile(
                        heuristic_vals[jnp.newaxis, :], (action_size, 1)
                    ).astype(KEY_DTYPE)
                else:
                    heuristic_vals = jnp.zeros_like(costs, dtype=KEY_DTYPE)
                    heuristic_vals = jnp.where(filled_tiles, heuristic_vals, jnp.inf)

                neighbour_keys = safe_weighted_f(
                    cost_weight, costs, heuristic_vals, filled_tiles, dtype=KEY_DTYPE
                )
                optimal_mask = flattened_filled_tiles.reshape(action_size, sr_batch_size)

            return neighbour_keys, heuristic_vals, optimal_mask

        return _eval_deferred_heuristic

    eval_forward = _build_eval_deferred_heuristic(
        puzzle.batched_get_neighbours,
        use_heuristic=True,
        enable_backward_value_lookahead=False,
    )
    eval_backward = _build_eval_deferred_heuristic(
        puzzle.batched_get_inverse_neighbours,
        use_heuristic=use_backward_heuristic,
        enable_backward_value_lookahead=backward_value_lookahead,
    )

    expand_forward_direction = build_bi_deferred_expand_direction(
        puzzle,
        cost_weight,
        look_ahead_pruning,
        eval_forward,
        is_forward=True,
        use_heuristic_in_pop=True,
    )
    expand_backward_direction = build_bi_deferred_expand_direction(
        puzzle,
        cost_weight,
        look_ahead_pruning,
        eval_backward,
        is_forward=False,
        use_heuristic_in_pop=True,
    )

    def loop_body(loop_state: BiLoopStateWithStates) -> BiLoopStateWithStates:
        """Main loop body for bidirectional A* deferred.

        Both directions run unconditionally each iteration, baton-passing the
        shared hash table so each direction inserts into the table already
        holding the other's states. Emptiness and the post-meeting tail are
        gated by masking `filled`, never by lax.cond — identity cond branches
        force full D2D copies of the carried buffers. An exhausted direction's
        PQ can never refill (each direction feeds only its own queue), so a
        masked no-op expansion is equivalent to skipping it.
        """
        bi_result = loop_state.bi_result
        solve_config = loop_state.solve_config
        inverse_solveconfig = loop_state.inverse_solveconfig

        bi_result, new_fwd_current, new_fwd_states, new_fwd_filled = expand_forward_direction(
            bi_result,
            solve_config,
            inverse_solveconfig,
            loop_state.params_forward,
            loop_state.current_forward,
            loop_state.states_forward,
            loop_state.filled_forward,
        )

        bwd_filled = loop_state.filled_backward
        if terminate_on_first_solution:
            # A meeting found by the forward pass ends the loop after this body;
            # the backward eval/PQ-insert would be dead work, so mask it off.
            bwd_filled = jnp.logical_and(bwd_filled, jnp.logical_not(bi_result.meeting.found))

        bi_result, new_bwd_current, new_bwd_states, new_bwd_filled = expand_backward_direction(
            bi_result,
            solve_config,
            inverse_solveconfig,
            loop_state.params_backward,
            loop_state.current_backward,
            loop_state.states_backward,
            bwd_filled,
        )

        return BiLoopStateWithStates(
            bi_result=bi_result,
            solve_config=solve_config,
            inverse_solveconfig=inverse_solveconfig,
            params_forward=loop_state.params_forward,
            params_backward=loop_state.params_backward,
            current_forward=new_fwd_current,
            current_backward=new_bwd_current,
            states_forward=new_fwd_states,
            states_backward=new_bwd_states,
            filled_forward=new_fwd_filled,
            filled_backward=new_bwd_filled,
        )

    return init_loop_state, loop_condition, loop_body


def bi_astar_d_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    spec: SearchBuildSpec = DEFAULT_SEARCH_BUILD_SPEC,
    *,
    look_ahead_pruning: bool = True,
    experimental_backward_value_lookahead: bool = False,
    experimental_backward_value_lookahead_k: int | None = None,
    terminate_on_first_solution: bool = True,
):
    """
    Builds and returns a JAX-accelerated bidirectional A* deferred search function.

    Combines bidirectional search with deferred heuristic evaluation for
    maximum efficiency when heuristics are expensive and branching factor is large.

    Args:
        puzzle: Puzzle instance (must support batched_get_inverse_neighbours)
        heuristic: Heuristic instance
        batch_size: Number of states to process in parallel per direction
        max_nodes: Combined shared hash-table capacity for BOTH directions (forward and
            backward share one table; this is the total node budget, not per-direction)
        spec: Shared build-time tuning knobs for search construction (including
            `expansion_margin` and `cost_weight`)
        look_ahead_pruning: Enable look-ahead pruning optimization.
            Note: Bidirectional deferred search requires look_ahead_pruning=True
            for correct termination condition. If False is passed, it will be
            forced to True with a warning.
        experimental_backward_value_lookahead: Experimental value-lookahead for
            backward deferred expansion. Disabled by default for stars parity.
        experimental_backward_value_lookahead_k: Number of backward candidates
            to refine when experimental_backward_value_lookahead=True.

    Returns:
        A JIT-compiled function that performs bidirectional A* deferred search
    """
    # Bidirectional deferred requires look_ahead_pruning for correct f-value computation
    # Without it, the termination condition based on get_min_f_value() can be incorrect
    import warnings

    if not look_ahead_pruning:
        warnings.warn(
            "Bidirectional A* deferred requires look_ahead_pruning=True for correct "
            "termination. Forcing look_ahead_pruning=True.",
            UserWarning,
        )
        look_ahead_pruning = True

    if experimental_backward_value_lookahead:
        warnings.warn(
            "experimental_backward_value_lookahead=True enables non-parity "
            "experimental behavior in bi_astar_d backward expansion.",
            UserWarning,
        )

    _require_no_workload_signature(spec)
    use_backward_heuristic = not heuristic.is_fixed
    init_loop_state, loop_condition, loop_body = _bi_astar_d_loop_builder(
        puzzle,
        heuristic,
        batch_size,
        max_nodes,
        spec.expansion_margin,
        spec.cost_weight,
        look_ahead_pruning,
        use_backward_heuristic=use_backward_heuristic,
        backward_value_lookahead=experimental_backward_value_lookahead,
        backward_value_lookahead_k=experimental_backward_value_lookahead_k,
        terminate_on_first_solution=terminate_on_first_solution,
    )

    def bi_astar_d(
        solve_config: Puzzle.SolveConfig,
        start: Puzzle.State,
        **kwargs: Any,
    ) -> BiDirectionalSearchResult:
        """Perform bidirectional A* deferred search."""
        loop_state = init_loop_state(solve_config, start, **kwargs)
        loop_state = jax.lax.while_loop(loop_condition, loop_body, loop_state)

        bi_result = loop_state.bi_result

        # With the shared table a meeting always carries valid slots on both sides, so
        # no edge-only materialization is needed before stamping solved fields.
        return stamp_bi_solved_from_meeting(bi_result)

    return compile_search_builder(bi_astar_d, puzzle, spec.show_compile_time, spec.warmup_inputs)
