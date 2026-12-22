"""Exhaustive 10-algorithm search catalog matrix and search-core invariant specs.

Author: tinker495.
Closes JAxtar#36 by verifying every entry in SEARCH_ALGORITHM_CATALOG against independent
pure-Python Dijkstra and action-replay oracles, alongside core search mechanics (margin
filtering, look-ahead pruning toggle, parent-chain unrolling/cycle guards, array ops,
PR #310 batch switcher / SL-MR3 chunked eval parity, ExpansionTrace, and trace budgets).
"""

from __future__ import annotations

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from puxle import LightsOut
from xtructure import HashIdx

from config.algorithm_registry import SEARCH_ALGORITHM_CATALOG, SearchAlgorithmEntry
from heuristic.lightsout_heuristic import LightsOutHeuristic
from JAxtar.annotate import ACTION_DTYPE
from JAxtar.expansion_trace import ExpansionTrace
from JAxtar.parent_chain import INVALID_PARENT_SENTINEL, walk_parent_chain
from JAxtar.search_build_spec import SearchBuildSpec
from JAxtar.stars.astar import astar_builder
from JAxtar.stars.astar_d import astar_d_builder
from JAxtar.stars.common import Parent
from JAxtar.stars.qstar import qstar_builder
from JAxtar.utils.array_ops import batched_state_equal, stable_partition_three
from JAxtar.utils.batch_switcher import variable_batch_switcher_builder
from JAxtar.utils.chunked_eval import build_masked_evaluator
from qfunction.q_base import QFromHeuristic
from tests.conftest import (
    ExactMicroHeuristic,
    MicroGraphPuzzle,
    ZeroMicroHeuristic,
    dijkstra_shortest_cost,
    replay_solution_trace,
)

# Unit-cost reversible 8-node graph:
#   0 -- 1 -- 2 -- 3 -- 4 (goal, depth 4 from 0)
#        |    |
#        5    6
#   7 (disconnected unsolvable component)
_CATALOG_EDGES: tuple[tuple[int, int, float], ...] = (
    (0, 1, 1.0),
    (1, 2, 1.0),
    (2, 3, 1.0),
    (3, 4, 1.0),
    (1, 5, 1.0),
    (2, 6, 1.0),
)

# Weighted diamond with cheaper multi-hop rediscovery of node 3 and two cheap decoy hops (5->6):
#   0 --(10)--> 3 --(1)--> 4  (cost 11)
#   0 --(1)---> 1 --(1)--> 2 --(1)--> 3 --(1)--> 4  (optimal cost 4)
#   0 --(1)---> 5 --(1)--> 6  (parallel cost 1 & 2 decoys so batch_size=2 and batch_size=4
#                              with min_expand_states=2 expand the cheap layers before node 3)
_DIAMOND_EDGES: tuple[tuple[int, int, float], ...] = (
    (0, 3, 10.0),
    (0, 1, 1.0),
    (0, 5, 1.0),
    (1, 2, 1.0),
    (5, 6, 1.0),
    (2, 3, 1.0),
    (3, 4, 1.0),
)

# Hourglass where both parents of node 3 share one batch in each direction:
#   0 --(1)--> 1 --(10)--> 3 --(10)--> 4 --(1)--> 6
#   0 --(1)--> 2 --(1)---> 3 --(1)---> 5 --(1)--> 6  (optimal cost 4)
# The expensive edges come first, so they own the lower action ids and batch rows.
_HOURGLASS_EDGES: tuple[tuple[int, int, float], ...] = (
    (0, 1, 1.0),
    (0, 2, 1.0),
    (1, 3, 10.0),
    (2, 3, 1.0),
    (3, 4, 10.0),
    (3, 5, 1.0),
    (4, 6, 1.0),
    (5, 6, 1.0),
)


def _build_catalog_solver(
    entry: SearchAlgorithmEntry,
    puzzle: MicroGraphPuzzle,
    heuristic,
    solve_config,
    warmup_state,
    *,
    batch_size: int = 4,
    max_nodes: int = 64,
    cost_weight: float = 1.0,
    bound_step: float = 0.0,
    max_path_len: int = 16,
    expansion_margin: float = float("inf"),
):
    model = heuristic if entry.component_kind == "heuristic" else QFromHeuristic(heuristic)
    spec = SearchBuildSpec(
        cost_weight=cost_weight,
        bound_step=bound_step,
        max_path_len=max_path_len,
        expansion_margin=expansion_margin,
        warmup_inputs=(solve_config, warmup_state),
    )
    return entry.builder_fn(puzzle, model, batch_size=batch_size, max_nodes=max_nodes, spec=spec)


# Author: tinker495.
# Every algorithm registered in SEARCH_ALGORITHM_CATALOG (all 10/10) must solve a multi-step
# depth-4 graph with independently replayed legal actions matching solved_cost, return a
# 0-action trace when start == goal, and report solved=False on a disconnected unsolvable state.
@pytest.mark.parametrize(
    "entry",
    SEARCH_ALGORITHM_CATALOG,
    ids=[entry.python_id for entry in SEARCH_ALGORITHM_CATALOG],
)
def test_search_catalog_matrix_all_ten_algorithms(entry: SearchAlgorithmEntry) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = MicroGraphPuzzle(
            num_nodes=8,
            edges=_CATALOG_EDGES,
            start_node=0,
            goal_node=4,
            reversible=True,
        )
        solve_config = puzzle.make_solve_config(4)
        start_depth4 = puzzle.make_state(0)
        start_goal = puzzle.make_state(4)
        start_unsolvable = puzzle.make_state(7)
        expected_cost = dijkstra_shortest_cost(8, _CATALOG_EDGES, 0, 4, reversible=True)
        assert expected_cost == 4.0

        heuristic = ExactMicroHeuristic(puzzle)
        search = _build_catalog_solver(
            entry,
            puzzle,
            heuristic,
            solve_config,
            start_depth4,
            batch_size=4,
            max_nodes=64,
            cost_weight=1.0,
            bound_step=1.0,
            max_path_len=16,
        )

        # 1. Depth-4 solvable state (exercises multi-step expansion and ID outer/inner loops).
        res_solved = search(solve_config, start_depth4)
        assert bool(res_solved.solved), f"{entry.python_id} failed to solve depth-4 graph"
        trace_solved = res_solved.to_solution_trace(puzzle=puzzle)
        replayed_cost = replay_solution_trace(puzzle, solve_config, start_depth4, trace_solved)
        assert float(res_solved.solved_cost) == pytest.approx(replayed_cost, abs=1e-5)
        assert replayed_cost == pytest.approx(expected_cost, abs=1e-5)

        # 2. Start == goal must return a 0-action solved trace with cost 0.0.
        res_goal = search(solve_config, start_goal)
        assert bool(res_goal.solved), f"{entry.python_id} failed on start == goal"
        trace_goal = res_goal.to_solution_trace(puzzle=puzzle)
        assert trace_goal.solved
        assert trace_goal.actions == ()
        assert float(res_goal.solved_cost) == pytest.approx(0.0, abs=1e-5)
        assert replay_solution_trace(puzzle, solve_config, start_goal, trace_goal) == 0.0

        # 3. Disconnected unsolvable state must terminate cleanly with solved=False.
        res_unsolvable = search(solve_config, start_unsolvable)
        assert not bool(res_unsolvable.solved), (
            f"{entry.python_id} falsely solved disconnected node"
        )
        trace_unsolvable = res_unsolvable.to_solution_trace(puzzle=puzzle)
        assert not trace_unsolvable.solved
        assert trace_unsolvable.actions == ()


# Author: tinker495.
# Under cost_weight=1.0 and an admissible zero heuristic on a weighted diamond graph where
# node 3 is first discovered at cost 10 and later rediscovered via 0->1->2->3 at cost 3,
# all optimal unidirectional solvers must return the exact Dijkstra cost (4.0).
@pytest.mark.parametrize(
    "python_id",
    ["astar", "astar_d", "qstar", "id_astar", "id_qstar"],
)
def test_weighted_diamond_rediscovery_optimality(python_id: str) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        entry = next(e for e in SEARCH_ALGORITHM_CATALOG if e.python_id == python_id)
        puzzle = MicroGraphPuzzle(
            num_nodes=7,
            edges=_DIAMOND_EDGES,
            start_node=0,
            goal_node=4,
            reversible=False,
        )
        solve_config = puzzle.make_solve_config(4)
        start = puzzle.make_state(0)
        oracle_cost = dijkstra_shortest_cost(7, _DIAMOND_EDGES, 0, 4, reversible=False)
        assert oracle_cost == 4.0

        search = _build_catalog_solver(
            entry,
            puzzle,
            ZeroMicroHeuristic(puzzle),
            solve_config,
            start,
            batch_size=2,
            max_nodes=64,
            cost_weight=1.0,
            bound_step=0.0,
            max_path_len=16,
        )
        res = search(solve_config, start)
        assert bool(res.solved)
        trace = res.to_solution_trace(puzzle=puzzle)
        replayed = replay_solution_trace(puzzle, solve_config, start, trace)
        assert replayed == pytest.approx(oracle_cost, abs=1e-5)
        assert float(res.solved_cost) == pytest.approx(oracle_cost, abs=1e-5)


# Author: tinker495.
# Eager searches insert every successor of a batch at once. When two parents reach node 3
# together, the cheaper row must win even though it comes second. Both parents are closed
# afterwards, so a wrong winner is never rediscovered. The hourglass repeats the conflict
# in the backward direction, because a correct opposite frontier would hide the error.
@pytest.mark.parametrize("python_id", ["astar", "bi_astar"])
def test_cheapest_duplicate_in_one_batch_wins(python_id: str) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        entry = next(e for e in SEARCH_ALGORITHM_CATALOG if e.python_id == python_id)
        puzzle = MicroGraphPuzzle(
            num_nodes=7,
            edges=_HOURGLASS_EDGES,
            start_node=0,
            goal_node=6,
            reversible=False,
        )
        solve_config = puzzle.make_solve_config(6)
        start = puzzle.make_state(0)
        oracle_cost = dijkstra_shortest_cost(7, _HOURGLASS_EDGES, 0, 6, reversible=False)
        assert oracle_cost == 4.0

        search = _build_catalog_solver(
            entry, puzzle, ZeroMicroHeuristic(puzzle), solve_config, start, batch_size=2
        )
        res = search(solve_config, start)
        assert bool(res.solved)
        trace = res.to_solution_trace(puzzle=puzzle)
        assert replay_solution_trace(puzzle, solve_config, start, trace) == oracle_cost
        assert float(res.solved_cost) == oracle_cost


# Author: tinker495.
# Finite expansion_margin (0.0 and 1.0) with min_expand_states refill/reinsertion and
# look_ahead_pruning=False on deferred solvers must preserve exact optimality on weighted graphs.
@pytest.mark.parametrize("expansion_margin", [0.0, 1.0])
def test_finite_expansion_margin_and_look_ahead_pruning_disabled(expansion_margin: float) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = MicroGraphPuzzle(
            num_nodes=7,
            edges=_DIAMOND_EDGES,
            start_node=0,
            goal_node=4,
            reversible=False,
        )
        solve_config = puzzle.make_solve_config(4)
        start = puzzle.make_state(0)
        oracle_cost = dijkstra_shortest_cost(7, _DIAMOND_EDGES, 0, 4, reversible=False)
        heuristic = ZeroMicroHeuristic(puzzle)
        spec = SearchBuildSpec(
            cost_weight=1.0,
            expansion_margin=expansion_margin,
            warmup_inputs=(solve_config, start),
        )

        for search_fn in (
            astar_builder(puzzle, heuristic, batch_size=4, max_nodes=64, spec=spec),
            astar_d_builder(
                puzzle, heuristic, batch_size=4, max_nodes=64, spec=spec, look_ahead_pruning=False
            ),
            qstar_builder(
                puzzle,
                QFromHeuristic(heuristic),
                batch_size=4,
                max_nodes=64,
                spec=spec,
                look_ahead_pruning=False,
            ),
        ):
            res = search_fn(solve_config, start)
            assert bool(res.solved)
            trace = res.to_solution_trace(puzzle=puzzle)
            assert replay_solution_trace(puzzle, solve_config, start, trace) == pytest.approx(
                oracle_cost, abs=1e-5
            )


# Author: tinker495.
# Regression for #329: uint8 action ids treated action 255 as ACTION_PAD and wrapped 256 to 0,
# so solvers reported solved with an empty or wrong path, or missed the solution. LightsOut(17)
# has 289 actions, and pressing one button from the goal is undone only by pressing it again,
# which fixes the expected path independently of the solver. 254 is the last id that worked.
@pytest.mark.parametrize(
    "entry",
    SEARCH_ALGORITHM_CATALOG,
    ids=[entry.python_id for entry in SEARCH_ALGORITHM_CATALOG],
)
def test_action_ids_beyond_uint8_survive_every_algorithm(entry: SearchAlgorithmEntry) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = LightsOut(size=17)
        solve_config = puzzle.get_solve_config()
        starts = {
            action: puzzle.get_actions(solve_config, solve_config.GoalSpec, action)[0]
            for action in (254, 255, 256, 288)
        }
        search = _build_catalog_solver(
            entry,
            puzzle,
            LightsOutHeuristic(puzzle),
            solve_config,
            starts[254],
            batch_size=4,
            max_nodes=4096,
        )
        for action, start in starts.items():
            trace = search(solve_config, start).to_solution_trace(puzzle=puzzle)
            assert trace.actions == (action,)
            assert replay_solution_trace(puzzle, solve_config, start, trace) == 1.0


# Author: tinker495.
# walk_parent_chain unrolls 16 hops per device dispatch; chains exceeding 16 hops must stitch
# consecutive blocks in exact target-to-root order, and cyclic tables must raise RuntimeError.
def test_walk_parent_chain_crosses_unrolled_block_and_detects_cycles() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        n_nodes = 26  # 25 hops crosses the 16-step _read_parent_block boundary.
        parent_idx = np.arange(n_nodes, dtype=np.uint32)
        parent_idx[0] = np.uint32(INVALID_PARENT_SENTINEL)
        parent_idx[1:] = np.arange(n_nodes - 1, dtype=np.uint32)
        actions = np.arange(n_nodes, dtype=ACTION_DTYPE)
        table = Parent(hashidx=HashIdx(index=jnp.asarray(parent_idx)), action=jnp.asarray(actions))

        indices, walked_actions = walk_parent_chain(table, start_index=25, max_steps=30)
        assert indices == list(range(25, -1, -1))
        assert walked_actions == list(range(25, 0, -1))

        # Introduce a 2-cycle (1 -> 2 -> 1) and ensure walk_parent_chain fails loudly.
        cyc_idx = np.array([INVALID_PARENT_SENTINEL, 2, 1], dtype=np.uint32)
        cyc_act = np.array([0, 1, 2], dtype=ACTION_DTYPE)
        cyc_table = Parent(hashidx=HashIdx(index=jnp.asarray(cyc_idx)), action=jnp.asarray(cyc_act))
        with pytest.raises(RuntimeError, match="max_steps"):
            walk_parent_chain(cyc_table, start_index=1, max_steps=10)


# Author: tinker495.
# batched_state_equal must return a per-row boolean vector (never a collapsed scalar), and
# stable_partition_three must group [cat2, cat1, cat0] while preserving within-class order.
def test_array_ops_batched_state_equal_and_stable_partition_three() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        lhs = {"a": jnp.array([[1, 2], [3, 4], [5, 6]]), "b": jnp.array([10, 20, 30])}
        rhs = {"a": jnp.array([[1, 2], [3, 9], [5, 6]]), "b": jnp.array([10, 20, 99])}
        eq = batched_state_equal(lhs, rhs)
        assert eq.shape == (3,)
        assert eq.tolist() == [True, False, False]

        with pytest.raises(ValueError, match="empty"):
            batched_state_equal({}, {})
        with pytest.raises(ValueError, match="mismatched"):
            batched_state_equal({"a": jnp.ones((2,))}, {"a": jnp.ones((2,)), "b": jnp.ones((2,))})

        mask2 = jnp.array([False, True, False, True, False, False, True, False])
        mask1 = jnp.array([True, True, False, False, True, False, False, True])
        invperm = stable_partition_three(mask2, mask1)
        got = invperm.tolist()
        # Independent Python reference: category 2 (mask2), then category 1 (mask1 & ~mask2), then 0.
        m2 = mask2.tolist()
        m1 = mask1.tolist()
        expected = (
            [i for i in range(8) if m2[i]]
            + [i for i in range(8) if m1[i] and not m2[i]]
            + [i for i in range(8) if not m2[i] and not m1[i]]
        )
        assert got == expected


# Author: tinker495.
# Direct, compact flat-switch, and SL-MR3 chunked evaluators in batch_switcher and chunked_eval
# must match an unchunked reference across boundary active counts (0, 1, 17, 128, 129, 255).
@pytest.mark.parametrize("active_count", [0, 1, 17, 128, 129, 255])
def test_batch_switcher_and_chunked_eval_parity_across_modes(active_count: int) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        max_n = 256
        inputs = jnp.arange(max_n, dtype=jnp.float32) * 0.5 + 1.0

        def eval_fn(scale: jax.Array, batch: jax.Array) -> jax.Array:
            return batch * scale + 0.25

        scale = jnp.float32(2.0)
        filled_prefix = jnp.arange(max_n) < active_count
        expected = jnp.where(filled_prefix, eval_fn(scale, inputs), jnp.inf)

        direct_sw = variable_batch_switcher_builder(
            eval_fn, max_batch_size=max_n, pad_value=jnp.inf, direct_eval=True
        )
        flat_sw = variable_batch_switcher_builder(
            eval_fn,
            max_batch_size=max_n,
            min_batch_size=32,
            pad_value=jnp.inf,
            preferred_batch_size=256,
            direct_eval=False,
        )
        slmr_sw = variable_batch_switcher_builder(
            eval_fn,
            max_batch_size=max_n,
            min_batch_size=32,
            pad_value=jnp.inf,
            preferred_batch_size=64,
            direct_eval=False,
        )

        for sw in (direct_sw, flat_sw, slmr_sw):
            out = sw(scale, inputs, filled_prefix)
            np.testing.assert_allclose(
                np.asarray(out[:active_count]),
                np.asarray(expected[:active_count]),
                atol=1e-5,
            )
            if active_count == 0:
                assert np.all(np.isposinf(np.asarray(out)))

        # Scattered (non-prefix) validity mask for build_masked_evaluator (direct vs SL-MR3).
        rng = np.random.default_rng(active_count + 7)
        scattered_mask = np.zeros(max_n, dtype=bool)
        if active_count > 0:
            scattered_mask[rng.choice(max_n, size=active_count, replace=False)] = True
        mask_arr = jnp.asarray(scattered_mask)
        ref_masked = jnp.where(mask_arr, jnp.maximum(0.0, eval_fn(scale, inputs)), jnp.inf)

        direct_me = build_masked_evaluator(eval_fn, flat_size=max_n, preferred_batch_size=None)
        slmr_me = build_masked_evaluator(eval_fn, flat_size=max_n, preferred_batch_size=64)
        for me in (direct_me, slmr_me):
            got = me(scale, inputs, mask_arr)
            np.testing.assert_allclose(
                np.asarray(got[scattered_mask]),
                np.asarray(ref_masked[scattered_mask]),
                atol=1e-3,
            )
            assert np.all(np.isposinf(np.asarray(got[~scattered_mask])))


# Author: tinker495.
# ExpansionTrace.from_raw must return None when no node was expanded (all pop_generation == -1)
# and otherwise filter strictly to pop_generation > -1 with matching original slot indices.
def test_expansion_trace_from_raw_filtering_and_empty_policy() -> None:
    empty = ExpansionTrace.from_raw(
        pop_generation=np.array([-1, -1, -1]),
        cost=np.array([0.0, 1.0, 2.0]),
        dist=np.array([0.0, 1.0, 2.0]),
    )
    assert empty is None

    trace = ExpansionTrace.from_raw(
        pop_generation=np.array([-1, 0, -1, 2, 1]),
        cost=np.array([9.0, 0.0, 9.0, 3.0, 1.0]),
        dist=np.array([9.0, 4.0, 9.0, 1.0, 2.0]),
        parent_indices=np.array([-1, -1, -1, 4, 1]),
        solved_index=3,
    )
    assert trace is not None
    assert trace.original_indices.tolist() == [1, 3, 4]
    assert trace.pop_generation.tolist() == [0, 2, 1]
    assert trace.cost.tolist() == [0.0, 3.0, 1.0]
    assert trace.dist.tolist() == [4.0, 1.0, 2.0]
    assert trace.parent_indices is not None and trace.parent_indices.tolist() == [-1, 4, 1]
    assert trace.solved_index == 3


# Author: tinker495.
# Repeated invocations of a compiled search function on different start states must reuse
# the single compiled trace without retracing (guarded by chex.assert_max_traces(1)).
def test_search_reuses_single_compiled_trace_across_calls() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = MicroGraphPuzzle(
            num_nodes=8, edges=_CATALOG_EDGES, start_node=0, goal_node=4, reversible=True
        )
        solve_config = puzzle.make_solve_config(4)

        class _CountingHeuristic(ExactMicroHeuristic):
            @chex.assert_max_traces(1)
            def batched_distance(self, heuristic_parameters, current):
                return super().batched_distance(heuristic_parameters, current)

        heuristic = _CountingHeuristic(puzzle)
        spec = SearchBuildSpec(warmup_inputs=(solve_config, puzzle.make_state(0)))
        search = astar_builder(puzzle, heuristic, batch_size=4, max_nodes=64, spec=spec)

        for node in (0, 1, 2):
            res = search(solve_config, puzzle.make_state(node))
            assert bool(res.solved)
