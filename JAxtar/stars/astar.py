from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle

from JAxtar.utils.jax_compile import compile_search_builder
from heuristic.heuristic_base import Heuristic
from JAxtar.annotate import ACTION_DTYPE, KEY_DTYPE, MIN_EVAL_BATCH_SIZE
from JAxtar.search_build_spec import DEFAULT_SEARCH_BUILD_SPEC, SearchBuildSpec
from JAxtar.stars.common import (
    Current,
    Parent,
    insert_priority_queue_batches,
    resolve_min_expand_states,
    select_best_solved_idx,
)
from JAxtar.stars.search_base_eager import (
    EagerSearchResult,
    LoopState,
    eager_loop_condition,
    init_eager_loop_state,
    row_heuristics,
)
from JAxtar.utils.array_ops import stable_partition_three
from JAxtar.utils.batch_switcher import variable_batch_switcher_builder


def _astar_loop_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    expansion_margin: float = jnp.inf,
    cost_weight: float = 1.0 - 1e-6,
    emit_workload_signature: bool = False,
    sparse_branch_cap: int | None = None,
):
    # The loop builder factors out loop init/condition/body so callers
    # can reuse intermediate loop data (e.g., parameters, queue state)
    # without retracing or reassembling the search plumbing each time.
    statecls = puzzle.State
    action_size = puzzle.action_size
    use_sparse = (
        sparse_branch_cap is not None
        and puzzle.supports_sparse_neighbours
        and sparse_branch_cap < action_size
    )

    variable_heuristic_batch_switcher = variable_batch_switcher_builder(
        heuristic.batched_distance,
        max_batch_size=batch_size,
        min_batch_size=MIN_EVAL_BATCH_SIZE,
        pad_value=jnp.inf,
    )
    min_expand_states = resolve_min_expand_states(batch_size, action_size, puzzle.is_reversible)

    def init_loop_state(solve_config: Puzzle.SolveConfig, start: Puzzle.State, **kwargs):
        search_result = EagerSearchResult.build(
            statecls,
            batch_size,
            max_nodes,
            action_size,
            expansion_margin=expansion_margin,
            min_expand_states=min_expand_states,
            emit_workload_signature=emit_workload_signature,
        )
        heuristic_parameters = heuristic.prepare_heuristic_parameters(solve_config, **kwargs)
        return init_eager_loop_state(
            puzzle,
            search_result,
            solve_config,
            start,
            heuristic_parameters,
            search_result.batch_size,
        )

    def loop_condition(loop_state: LoopState):
        return eager_loop_condition(puzzle, loop_state)

    def _process_candidates(
        search_result: EagerSearchResult,
        heuristic_parameters: Any,
        flatten_neighbours: Puzzle.State,
        flatten_filleds: jax.Array,
        flatten_nextcosts: jax.Array,
        flatten_parents: Parent,
        num_rows: int,
    ) -> EagerSearchResult:
        sr_batch_size = search_result.batch_size
        unflatten_shape = (num_rows, sr_batch_size)

        (
            search_result.hashtable,
            flatten_new_states_mask,
            cheapest_uniques_mask,
            hash_idx,
        ) = search_result.hashtable.parallel_insert(
            flatten_neighbours, flatten_filleds, flatten_nextcosts
        )

        def _update_insert_stats(sr: EagerSearchResult):
            cand_total_delta = jnp.sum(jnp.ones_like(flatten_filleds, dtype=jnp.int32)).astype(
                jnp.int32
            )
            return replace(
                sr,
                xtr_cand_total=sr.xtr_cand_total + cand_total_delta,
                xtr_cand_valid=sr.xtr_cand_valid + jnp.sum(flatten_filleds).astype(jnp.int32),
                xtr_cand_unique=sr.xtr_cand_unique
                + jnp.sum(cheapest_uniques_mask).astype(jnp.int32),
                xtr_ht_inserted=sr.xtr_ht_inserted
                + jnp.sum(flatten_new_states_mask).astype(jnp.int32),
            )

        search_result = jax.lax.cond(
            search_result.xtr_enabled,
            _update_insert_stats,
            lambda sr: sr,
            search_result,
        )

        # It must also be cheaper than any previously found path to this state.
        optimal_mask = jnp.less(flatten_nextcosts, search_result.get_cost(hash_idx))

        # Combine all conditions for the final decision.
        final_process_mask = jnp.logical_and(cheapest_uniques_mask, optimal_mask)

        def _update_accept_stats(sr: EagerSearchResult):
            return replace(
                sr, xtr_accept=sr.xtr_accept + jnp.sum(final_process_mask).astype(jnp.int32)
            )

        search_result = jax.lax.cond(
            search_result.xtr_enabled,
            _update_accept_stats,
            lambda sr: sr,
            search_result,
        )

        # Update the cost (g-value) for the newly found optimal paths before they are
        # masked out. This ensures the cost table is always up-to-date.
        # cheapest_uniques_mask selects at most one entry per hash index, so the
        # masked scatter needs no first-true-wins resolution (unique_indices).
        search_result.cost, search_result.parent = xnp.update_on_condition(
            (search_result.cost, search_result.parent),
            hash_idx.index,
            final_process_mask,
            (flatten_nextcosts, flatten_parents),  # Use costs before they are set to inf
            unique_indices=True,
        )

        # Apply the final mask: deactivate non-optimal nodes by setting their cost to infinity
        # and updating the insertion flag. This ensures they are ignored in subsequent steps.
        flatten_nextcosts = jnp.where(final_process_mask, flatten_nextcosts, jnp.inf)
        # Stable partition to group useful entries first.
        # Improves computational efficiency by gathering only batches with samples that need updates.
        invperm = stable_partition_three(flatten_new_states_mask, final_process_mask)

        flatten_final_process_mask = final_process_mask[invperm]
        flatten_new_states_mask = flatten_new_states_mask[invperm]
        flatten_neighbours = flatten_neighbours[invperm]
        flatten_nextcosts = flatten_nextcosts[invperm]

        hash_idx = hash_idx[invperm]
        vals = Current(hashidx=hash_idx, cost=flatten_nextcosts).reshape(unflatten_shape)
        neighbours = flatten_neighbours.reshape(unflatten_shape)
        new_states_mask = flatten_new_states_mask.reshape(unflatten_shape)
        final_process_mask = flatten_final_process_mask.reshape(unflatten_shape)

        search_result.dist, neighbour_heurs = row_heuristics(
            heuristic.batched_distance,
            variable_heuristic_batch_switcher,
            heuristic_parameters,
            neighbours,
            vals,
            new_states_mask,
            search_result.dist,
            sr_batch_size,
            num_rows,
        )
        neighbour_keys = (cost_weight * vals.cost + neighbour_heurs).astype(KEY_DTYPE)
        return insert_priority_queue_batches(
            search_result,
            neighbour_keys,
            vals,
            final_process_mask,
            prefix_rows=True,
        )

    def loop_body(loop_state: LoopState):
        search_result = loop_state.search_result
        solve_config = loop_state.solve_config
        heuristic_parameters = loop_state.params
        current = loop_state.current
        filled = loop_state.filled
        states = search_result.get_state(current.hashidx)
        sr_batch_size = search_result.batch_size

        if use_sparse:
            assert sparse_branch_cap is not None
            k_cap = int(sparse_branch_cap)
            max_nnz = k_cap * sr_batch_size
            ragged, overflow = puzzle.batched_get_neighbours_ragged(
                solve_config, states, filled, max_nnz=max_nnz
            )

            def _sparse_branch(sr: EagerSearchResult) -> EagerSearchResult:
                active = jnp.arange(max_nnz, dtype=jnp.int32) < ragged.total_size
                safe_parent_idx = jnp.where(active, ragged.values.parent_idx, jnp.int32(0))
                flatten_nextcosts = jnp.where(
                    active,
                    (current.cost[safe_parent_idx] + ragged.values.cost).astype(KEY_DTYPE),
                    jnp.inf,
                )
                flatten_filleds = active & jnp.isfinite(flatten_nextcosts)
                flatten_parents = Parent(
                    hashidx=current.hashidx[safe_parent_idx],
                    action=ragged.values.action.astype(ACTION_DTYPE),
                )
                return _process_candidates(
                    sr,
                    heuristic_parameters,
                    ragged.values.state,
                    flatten_filleds,
                    flatten_nextcosts,
                    flatten_parents,
                    k_cap,
                )

            def _overflow_fallback_branch(sr: EagerSearchResult) -> EagerSearchResult:
                # Action-chunked fallback keeps peak candidate memory bounded to
                # (k_cap, sr_batch_size) while preserving exact A* completeness.
                num_chunks = (action_size + k_cap - 1) // k_cap
                parent_index = jnp.tile(
                    jnp.arange(sr_batch_size, dtype=jnp.int32)[jnp.newaxis, :],
                    (k_cap, 1),
                )
                parent_hashidx = current.hashidx[parent_index]

                def _chunk_body(chunk_idx: jax.Array, cur_sr: EagerSearchResult):
                    chunk_actions = chunk_idx * k_cap + jnp.arange(k_cap, dtype=jnp.int32)
                    action_valid = chunk_actions < action_size
                    safe_actions = jnp.where(action_valid, chunk_actions, jnp.int32(0))
                    chunk_neighbours, chunk_ncost = jax.vmap(
                        lambda act: puzzle.batched_get_actions(
                            solve_config,
                            states,
                            jnp.full((sr_batch_size,), act, dtype=jnp.int32),
                            filled,
                        )
                    )(safe_actions)
                    chunk_ncost = jnp.where(action_valid[:, jnp.newaxis], chunk_ncost, jnp.inf)
                    nextcosts = (current.cost[jnp.newaxis, :] + chunk_ncost).astype(KEY_DTYPE)
                    filleds = jnp.isfinite(nextcosts)
                    parent_action = jnp.tile(
                        chunk_actions.astype(ACTION_DTYPE)[:, jnp.newaxis],
                        (1, sr_batch_size),
                    )
                    parent = Parent(hashidx=parent_hashidx, action=parent_action)
                    return _process_candidates(
                        cur_sr,
                        heuristic_parameters,
                        chunk_neighbours.flatten(),
                        filleds.flatten(),
                        nextcosts.flatten(),
                        parent.flatten(),
                        k_cap,
                    )

                return jax.lax.fori_loop(0, num_chunks, _chunk_body, sr)

            search_result = jax.lax.cond(
                overflow, _overflow_fallback_branch, _sparse_branch, search_result
            )
        else:
            neighbours, ncost = puzzle.batched_get_neighbours(solve_config, states, filled)
            parent_action = jnp.tile(
                jnp.arange(action_size, dtype=ACTION_DTYPE)[:, jnp.newaxis],
                (1, sr_batch_size),
            )  # [n_neighbours, batch_size]
            nextcosts = (current.cost[jnp.newaxis, :] + ncost).astype(
                KEY_DTYPE
            )  # [n_neighbours, batch_size]
            filleds = jnp.isfinite(nextcosts)  # [n_neighbours, batch_size]
            # Use int32 for indexing; ACTION_DTYPE (uint8) overflows when batch_size > 255.
            parent_index = jnp.tile(
                jnp.arange(sr_batch_size, dtype=jnp.int32)[jnp.newaxis, :],
                (action_size, 1),
            )  # [n_neighbours, batch_size]

            parent = Parent(
                hashidx=current.hashidx[parent_index],
                action=parent_action,
            )
            search_result = _process_candidates(
                search_result,
                heuristic_parameters,
                neighbours.flatten(),
                filleds.flatten(),
                nextcosts.flatten(),
                parent.flatten(),
                action_size,
            )

        search_result, current, filled = search_result.pop_full()
        return LoopState(
            search_result=search_result,
            solve_config=solve_config,
            params=heuristic_parameters,
            current=current,
            filled=filled,
        )

    return init_loop_state, loop_condition, loop_body


def astar_builder(
    puzzle: Puzzle,
    heuristic: Heuristic,
    batch_size: int = 1024,
    max_nodes: int = int(1e6),
    spec: SearchBuildSpec = DEFAULT_SEARCH_BUILD_SPEC,
):
    """
    Builds and returns a JAX-accelerated A* search function.

    Args:
        puzzle: Puzzle instance that defines the problem space and operations.
        heuristic: Heuristic instance that provides state evaluation.
        batch_size: Number of states to process in parallel (default: 1024).
        max_nodes: Maximum number of nodes to explore before terminating (default: 1e6).
        spec: Shared build-time tuning knobs for search construction.

    Returns:
        A function that performs A* search given a start state and solve configuration.
    """

    init_loop_state, loop_condition, loop_body = _astar_loop_builder(
        puzzle,
        heuristic,
        batch_size,
        max_nodes,
        spec.expansion_margin,
        spec.cost_weight,
        spec.emit_workload_signature,
        spec.sparse_branch_cap,
    )

    def astar(
        solve_config: Puzzle.SolveConfig,
        start: Puzzle.State,
        **kwargs: Any,
    ) -> EagerSearchResult:
        """
        astar is the implementation of the A* algorithm.
        """
        loop_state = init_loop_state(solve_config, start, **kwargs)
        loop_state = jax.lax.while_loop(loop_condition, loop_body, loop_state)
        search_result = loop_state.search_result
        current = loop_state.current
        filled = loop_state.filled
        states = search_result.get_state(current.hashidx)
        solved = puzzle.batched_is_solved(solve_config, states)
        solved = jnp.logical_and(solved, filled)
        search_result.solved = solved.any()
        search_result.solved_idx = select_best_solved_idx(current, solved)
        return search_result

    return compile_search_builder(astar, puzzle, spec.show_compile_time, spec.warmup_inputs)
