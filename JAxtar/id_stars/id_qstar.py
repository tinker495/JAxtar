"""
Iterative Deepening Q* (ID-Q*) Search Implementation
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle

from JAxtar.annotate import ACTION_DTYPE, ACTION_PAD, KEY_DTYPE, MIN_EVAL_BATCH_SIZE
from JAxtar.search_build_spec import (
    DEFAULT_SEARCH_BUILD_SPEC,
    SearchBuildSpec,
    _require_no_workload_signature,
)
from JAxtar.id_stars.id_frontier import (
    IDFrontier,
    build_flat_children,
    build_frontier_node_batch,
    build_id_node_batch,
    update_action_history,
    validate_non_backtracking_steps,
)
from JAxtar.id_stars.search_base import (
    FRONTIER_MAX_STEPS,
    IDLoopState,
    IDSearchResult,
    apply_non_backtracking,
    apply_standard_deduplication,
    build_frontier_cond,
    build_inner_cond,
    build_outer_loop,
    finalize_builder,
    merge_frontier_solution,
)
from JAxtar.utils.batch_switcher import variable_batch_switcher_builder
from qfunction.q_base import QFunction


def _id_qstar_frontier_builder(
    puzzle: Puzzle,
    q_fn: QFunction,
    batch_size: int = 1024,
    cost_weight: float = 1.0,
    non_backtracking_steps: int = 3,
    max_path_len: int = 256,
):
    """
    Q-optimized frontier builder for ID-Q*.
    Evaluates Q on parent states and uses the action scores to rank children.
    """
    action_size = puzzle.action_size
    flat_size = action_size * batch_size
    statecls = puzzle.State
    empty_trail_flat = statecls.default((flat_size, 0))

    non_backtracking_steps = validate_non_backtracking_steps(non_backtracking_steps)
    trail_indices = jnp.arange(non_backtracking_steps, dtype=jnp.int32)

    IDNodeBatch = build_frontier_node_batch(statecls, non_backtracking_steps, max_path_len)

    variable_q_parent_switcher = variable_batch_switcher_builder(
        q_fn.batched_q_value,
        max_batch_size=batch_size,
        min_batch_size=MIN_EVAL_BATCH_SIZE,
        pad_value=jnp.inf,
    )

    def generate_frontier(
        solve_config: Puzzle.SolveConfig, start: Puzzle.State, **kwargs
    ) -> IDFrontier:
        if "h_params" in kwargs:
            q_params = kwargs["h_params"]
        else:
            q_params = q_fn.prepare_q_parameters(solve_config, **kwargs)

        init_val = IDFrontier.initialize_from_start(
            puzzle,
            solve_config,
            start,
            batch_size,
            non_backtracking_steps,
            max_path_len,
        )

        action_ids = jnp.arange(action_size, dtype=jnp.int32)
        cond_bounded = build_frontier_cond(batch_size)

        def body_bounded(val: tuple[IDFrontier, jax.Array]):
            frontier, i = val

            states = frontier.states
            gs = frontier.costs
            depth = frontier.depths
            valid = frontier.valid_mask
            trail = frontier.trail
            action_history = frontier.action_history

            neighbours, step_costs = puzzle.batched_get_neighbours(solve_config, states, valid)

            (
                flat_states,
                flat_g,
                flat_depth,
                flat_trail,
                flat_valid,
            ) = build_flat_children(
                neighbours,
                step_costs,
                gs,
                depth,
                states,
                trail,
                action_size,
                batch_size,
                flat_size,
                non_backtracking_steps,
                empty_trail_flat,
                valid,
            )

            # The frontier keeps the inline history: it is one batch-wide array that never
            # reaches the stack, and it seeds the arena's immutable prefix.
            flat_action_history = update_action_history(
                action_history,
                depth,
                action_ids,
                action_size,
                batch_size,
                flat_size,
                max_path_len,
            )
            flat_action_history = jnp.where(
                flat_valid[:, None],
                flat_action_history,
                jnp.full_like(flat_action_history, ACTION_PAD),
            )

            (
                any_solved,
                found_sol_state,
                found_sol_cost,
                found_sol_actions,
                _,
            ) = IDSearchResult.detect_solution(
                puzzle,
                solve_config,
                flat_states,
                flat_g,
                flat_action_history,
                flat_valid,
            )

            (
                new_solved,
                new_sol_state,
                new_sol_cost,
                new_sol_actions,
            ) = merge_frontier_solution(
                frontier,
                any_solved,
                found_sol_state,
                found_sol_cost,
                found_sol_actions,
            )

            q_vals = variable_q_parent_switcher(q_params, states, valid).astype(KEY_DTYPE)
            q_vals = jnp.where(valid[:, None], q_vals, jnp.inf)
            q_vals = jnp.maximum(0.0, q_vals)  # Ensure non-negative Q-values
            q_vals = q_vals.transpose()
            f_vals = (cost_weight * gs[jnp.newaxis, :] + q_vals).astype(KEY_DTYPE)
            flat_f = f_vals.reshape((flat_size,))

            unique_mask = xnp.unique_mask(
                flat_states,
                key=flat_g,
                filled=flat_valid,
            )
            flat_valid = jnp.logical_and(flat_valid, unique_mask)
            flat_valid = apply_non_backtracking(
                flat_states,
                states,
                trail,
                depth,
                flat_valid,
                non_backtracking_steps,
                action_size,
                flat_size,
                trail_indices,
                batch_size,
            )

            flat_batch = IDNodeBatch(
                state=flat_states,
                cost=flat_g,
                depth=flat_depth,
                trail=flat_trail,
                action_history=flat_action_history,
            )

            f_safe = jnp.where(flat_valid, jnp.nan_to_num(flat_f, nan=1e5, posinf=1e5), jnp.inf)

            new_frontier = frontier.select_top_k(
                flat_batch,
                flat_valid,
                f_safe,
                batch_size,
                new_solved,
                new_sol_state,
                new_sol_cost,
                new_sol_actions,
            )

            return (new_frontier, i + 1)

        init_loop = (init_val, jnp.array(0, dtype=jnp.int32))
        final_val = jax.lax.while_loop(cond_bounded, body_bounded, init_loop)
        final_frontier, _ = final_val

        return final_frontier

    return generate_frontier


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
    statecls = puzzle.State
    action_size = puzzle.action_size
    flat_size = action_size * batch_size
    empty_trail_flat = statecls.default((flat_size, 0))
    non_backtracking_steps = validate_non_backtracking_steps(non_backtracking_steps)
    trail_indices = jnp.arange(non_backtracking_steps, dtype=jnp.int32)
    action_ids = jnp.arange(action_size, dtype=jnp.int32)

    IDNodeBatch = build_id_node_batch(statecls, non_backtracking_steps)

    variable_q_parent_switcher = variable_batch_switcher_builder(
        q_fn.batched_q_value,
        max_batch_size=batch_size,
        min_batch_size=MIN_EVAL_BATCH_SIZE,
        pad_value=jnp.inf,
    )

    def _min_q(q_params, states, valid_mask):
        q_vals = variable_q_parent_switcher(q_params, states, valid_mask).astype(KEY_DTYPE)
        q_vals = jnp.where(valid_mask[:, None], q_vals, jnp.inf)
        q_vals = jnp.maximum(0.0, q_vals)  # Ensure non-negative Q-values
        return jnp.min(q_vals, axis=-1)

    # Limit the BFS histories and their arena blocks together. DFS keeps the full budget.
    frontier_stride = min(max_path_len, FRONTIER_MAX_STEPS)
    generate_frontier = _id_qstar_frontier_builder(
        puzzle,
        q_fn,
        batch_size=batch_size,
        cost_weight=cost_weight,
        non_backtracking_steps=non_backtracking_steps,
        max_path_len=frontier_stride,
    )

    def init_loop_state(solve_config: Puzzle.SolveConfig, start: Puzzle.State, **kwargs):
        search_result = IDSearchResult.build(
            statecls,
            capacity=max_nodes,
            action_size=action_size,
            non_backtracking_steps=non_backtracking_steps,
            max_path_len=max_path_len,
            frontier_size=batch_size,
            frontier_stride=frontier_stride,
        )

        q_parameters = q_fn.prepare_q_parameters(solve_config, **kwargs)

        frontier = generate_frontier(solve_config, start, h_params=q_parameters)

        search_result, frontier = search_result.initialize_from_frontier(
            frontier,
            cost_weight,
            _min_q,
            q_parameters,
        )

        return IDLoopState(
            search_result=search_result,
            solve_config=solve_config,
            params=q_parameters,
            frontier=frontier,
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

        # get_top_batch produces a tail-packed valid_mask; reverse to a prefix so
        # variable_q_parent_switcher slices real parents instead of head padding.
        rev_parents = jax.tree_util.tree_map(lambda a: a[::-1], parents)
        q_vals = variable_q_parent_switcher(params, rev_parents, valid_mask[::-1])[::-1].astype(
            KEY_DTYPE
        )
        q_vals = jnp.where(valid_mask[:, None], q_vals, jnp.inf)
        q_vals = jnp.maximum(0.0, q_vals)
        q_vals = q_vals.transpose()
        f_vals = (cost_weight * parent_costs[jnp.newaxis, :] + q_vals).astype(KEY_DTYPE)
        flat_f = f_vals.reshape((flat_size,))

        # --- Optimization: Deduplication (before the bound split, matching id_astar) ---
        # Dedup/backtracking must run before deriving next_bound, otherwise duplicate and
        # backtracking children with f > bound would drag next_bound below the true minimum
        # f of genuinely-expandable pruned nodes, causing wasted re-expansion thresholds.
        # expand_and_push(update_next_bound=True) below applies the keep split (f <= bound)
        # and computes next_bound from the POST-dedup pruned set.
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

        flat_batch = IDNodeBatch(
            state=flat_neighbours,
            cost=flat_g,
            depth=flat_depth,
            trail=flat_trail,
            parent_trace=flat_parent_trace,
            action=flat_action,
        )

        # Same unconditional masked push as id_astar.py: lax.cond here costs a
        # full pass-through copy of the packed stack store per iteration plus a
        # host predicate sync; the all-False mask path is a bit-exact no-op.
        push_valid = jnp.logical_and(flat_valid, jnp.logical_not(any_solved))
        return_sr = sr_solved.expand_and_push(
            flat_batch, flat_f, push_valid, update_next_bound=True
        )

        return replace(loop_state, search_result=return_sr)

    outer_cond, outer_body = build_outer_loop(inner_cond, inner_body, bound_step)

    return init_loop_state, outer_cond, outer_body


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
