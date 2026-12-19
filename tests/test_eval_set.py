"""Evaluation-set specifications by tinker495."""

from unittest.mock import Mock, patch

import jax
import jax.numpy as jnp
import numpy as np
from puxle import DotKnot, LightsOut
from puxle.benchmark import Benchmark, BenchmarkSample
from puxle.core.trajectory import PuzzleTrajectory

from helpers.eval_set import build_benchmark_optimal_eval_set, build_trajectory_eval_set
from helpers.metrics import EDGE_DST_GOAL


def test_colliding_states_keep_distinct_costs_and_edges() -> None:
    # Author: tinker495. Two high bits in adjacent uint32 words cancel in the
    # wide-key prefilter with x64 off. Every path visits the two distinct
    # boards B -> A -> goal. Losing B would also silently remove its edge to A.
    with jax.enable_x64(False):
        puzzle = LightsOut(size=13)
        paths = 512
        count = 2 * paths
        boards = jnp.zeros((2, 169), dtype=jnp.uint8).at[:, 0].set(1)
        boards = boards.at[1, jnp.array([31, 63])].set(1)
        trajectory = PuzzleTrajectory(
            solve_configs=jax.tree.map(
                lambda x: jnp.broadcast_to(x, (count, *x.shape)), puzzle.get_solve_config()
            ),
            states=jax.vmap(lambda board: puzzle.State.from_unpacked(board=board))(
                jnp.tile(boards, (paths, 1))
            ),
            move_costs=jnp.tile(jnp.array([1.0, 2.0]), paths),
            move_costs_tm1=jnp.tile(jnp.array([0.0, 1.0]), paths),
            actions=jnp.zeros(count, dtype=jnp.int32),
            action_costs=jnp.ones(count),
            parent_indices=jnp.arange(count, dtype=jnp.int32).at[::2].set(0) - 1,
            trajectory_indices=jnp.repeat(jnp.arange(paths), 2),
            step_indices=jnp.tile(jnp.arange(2), paths),
        )
        with patch("helpers.eval_set.create_target_shuffled_path", return_value=trajectory):
            result = build_trajectory_eval_set(puzzle, k_max=2, max_states=count)

    assert result is not None
    np.testing.assert_array_equal(result.distances, [1.0, 2.0])
    np.testing.assert_array_equal(result.states.uint32ed, trajectory.states[:2].uint32ed)
    np.testing.assert_array_equal(result.edge_dst_idx, [EDGE_DST_GOAL, 0])
    np.testing.assert_array_equal(result.edge_step_cost, [1.0, 1.0])


def test_benchmark_path_with_leafless_solve_config() -> None:
    # Author: tinker495. DotKnot stores both endpoints in the board. Its
    # SolveConfig has no arrays and contributes no words to a row key. Two
    # right moves join the endpoints. The first move must point to the
    # second row and the last move must point to the goal outside the set.
    puzzle = DotKnot(size=4, color_num=1)
    start = puzzle.State.from_unpacked(board=jnp.array([1, 0, 2] + [0] * 13, dtype=jnp.uint8))
    benchmark = Mock(spec=Benchmark)
    benchmark.sample_ids.return_value = [0]
    benchmark.get_sample.return_value = BenchmarkSample(
        state=start,
        solve_config=puzzle.get_solve_config(),
        optimal_action_sequence=["1", "1"],
        optimal_path=None,
        optimal_path_costs=2.0,
    )
    result = build_benchmark_optimal_eval_set(puzzle, benchmark, benchmark_name="dotknot")

    assert result is not None
    assert isinstance(result.solve_configs, puzzle.SolveConfig)
    np.testing.assert_array_equal(result.distances, [2.0, 1.0])
    np.testing.assert_array_equal(result.edge_dst_idx, [1, EDGE_DST_GOAL])
    np.testing.assert_array_equal(result.edge_step_cost, [1.0, 1.0])
