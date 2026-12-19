"""CPU search specifications requested and approved by tinker495."""

import math
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from puxle import SlidePuzzle
from xtructure import HashTable

from heuristic.slidepuzzle_heuristic import SlidePuzzleHeuristic
from JAxtar.id_stars.id_astar import id_astar_builder
from JAxtar.id_stars.id_qstar import id_qstar_builder
from JAxtar.search_build_spec import SearchBuildSpec
from JAxtar.stars.astar import astar_builder
from JAxtar.stars.astar_d import astar_d_builder
from JAxtar.stars.qstar import qstar_builder
from qfunction.q_base import QFromHeuristic


# Author: tinker495.
# A search can return normally without solving a puzzle. These CPU cases require
# A*, deferred A*, and Q* to solve the same fixed, non-goal board without model
# downloads. Replaying every returned action checks legal transitions and goal
# arrival independently of the search's solved flag; optimality is not required.
@pytest.mark.parametrize("algorithm", ["astar", "astar-d", "qstar"])
def test_small_puzzle_solution_on_cpu(algorithm: str) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = SlidePuzzle(size=3)
        solve_config = puzzle.get_solve_config()
        start = puzzle.State.from_unpacked(
            board=jnp.array([1, 2, 3, 4, 0, 6, 7, 5, 8], dtype=jnp.uint8)
        )
        assert not bool(puzzle.is_solved(solve_config, start))
        heuristic = SlidePuzzleHeuristic(puzzle)
        spec = SearchBuildSpec(warmup_inputs=(solve_config, start))
        if algorithm == "qstar":
            search = qstar_builder(
                puzzle, QFromHeuristic(heuristic), batch_size=16, max_nodes=256, spec=spec
            )
        else:
            builder = {"astar": astar_builder, "astar-d": astar_d_builder}[algorithm]
            search = builder(puzzle, heuristic, batch_size=16, max_nodes=256, spec=spec)
        result = search(solve_config, start)
        assert {device.platform for device in result.solved.devices()} == {"cpu"}
        assert bool(result.solved)
        # Author: tinker495. The whole path must use one ordered public slot
        # read. Replay each action to check both intermediate and final states.
        with patch.object(
            HashTable, "read_slots", autospec=True, side_effect=HashTable.read_slots
        ) as read:
            trace = result.to_solution_trace(puzzle=puzzle)
        read.assert_called_once()
        assert trace.solved
        assert trace.actions
        assert trace.states is not None
        assert len(trace.states) == len(trace.actions) + 1
        current = start
        np.testing.assert_array_equal(trace.states[0].board_unpacked, start.board_unpacked)
        for action, recorded in zip(trace.actions, trace.states[1:], strict=True):
            assert 0 <= action < puzzle.action_size
            current, cost = puzzle.get_actions(solve_config, current, action)
            assert math.isfinite(float(cost)), f"Invalid action {action}"
            np.testing.assert_array_equal(recorded.board_unpacked, current.board_unpacked)
        assert bool(puzzle.is_solved(solve_config, current))
        np.testing.assert_array_equal(current.board_unpacked, solve_config.GoalSpec.board_unpacked)


# Author: tinker495. A single right move solves this board. At depth one,
# the goal alone has minimum distance for ID-A*. With QFromHeuristic all
# three legal children tie: a move from the goal costs 1 and leaves distance
# 1, and each other child can return to the start at the same total cost.
# Count the initial stack writes even for a frontier solution. Disabling or
# enabling a trail cannot change either the first move or those counts.
@pytest.mark.parametrize("steps", [0, 2])
@pytest.mark.parametrize(("algorithm", "nodes"), [("id-astar", 1), ("id-qstar", 3)])
def test_id_frontier_solution_on_cpu(algorithm: str, nodes: int, steps: int) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = SlidePuzzle(size=3)
        solve_config = puzzle.get_solve_config()
        start = puzzle.State.from_unpacked(
            board=jnp.array([1, 2, 3, 4, 5, 6, 7, 0, 8], dtype=jnp.uint8)
        )
        heuristic = SlidePuzzleHeuristic(puzzle)
        spec = SearchBuildSpec(warmup_inputs=(solve_config, start), max_path_len=16)
        if algorithm == "id-astar":
            search = id_astar_builder(
                puzzle,
                heuristic,
                batch_size=1024,
                max_nodes=4096,
                spec=spec,
                non_backtracking_steps=steps,
            )
        else:
            search = id_qstar_builder(
                puzzle,
                QFromHeuristic(heuristic),
                batch_size=1024,
                max_nodes=4096,
                spec=spec,
                non_backtracking_steps=steps,
            )
        result = search(solve_config, start)
        trace = result.to_solution_trace(puzzle=puzzle)
        assert trace.solved
        assert trace.actions == (0,)
        assert int(result.generated_size) == nodes
