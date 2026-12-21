"""Regression specifications for Phase 2A bug fixes (EC1, EC14, EC17, EC18, scan offsets).

Author: tinker495.
Locks in unambiguous bug fixes on JAxtar origin/main:
- EC1: cost_weight == 0.0 must never produce 0.0 * inf = NaN keys in priority queues or bounds.
- EC14: BiDirectionalSearchResult terminate_on_first_solution=False must initialize root dist
  and include priority_queue.min_key in get_min_f_value so optimal paths via PQ are found.
- EC17: compile_search_builder / warmup_search_fn must compile via .lower().compile() without
  executing a full search loop and must invoke non-.lower callables at most once.
- EC18: HLGHead.train_loss must bound its Newton step and denominator z so boundary targets
  across extreme sigmas produce valid finite probabilities summing to 1 and finite gradients.
- flatten_scanned_paths: trajectory_indices must be offset across concatenated scan chunks.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from puxle import SlidePuzzle

from heuristic.slidepuzzle_heuristic import SlidePuzzleHeuristic
from JAxtar.bi_stars.bi_astar import bi_astar_builder
from JAxtar.bi_stars.bi_astar_d import bi_astar_d_builder
from JAxtar.bi_stars.bi_search_base import (
    build_bi_search_result,
    get_min_f_value,
    initialize_bi_loop_common,
)
from JAxtar.id_stars.id_astar import id_astar_builder
from JAxtar.id_stars.id_qstar import id_qstar_builder
from JAxtar.search_build_spec import SearchBuildSpec
from JAxtar.stars.astar import astar_builder
from JAxtar.stars.astar_d import astar_d_builder
from JAxtar.stars.search_base_eager import EagerSearchResult
from JAxtar.utils.jax_compile import compile_search_builder, warmup_search_fn
from neural_util.heads import HLGHead
from qfunction.q_base import QFromHeuristic
from tests.conftest import (
    MicroGraphPuzzle,
    ZeroMicroHeuristic,
    dijkstra_shortest_cost,
    replay_solution_trace,
)
from train_util.sampling import flatten_scanned_paths


# Author: tinker495.
# Setting cost_weight=0.0 (greedy best-first search) must not generate 0.0 * inf = NaN keys
# in priority-queue stores/buffers or ID f-scores across astar, astar_d, bi_astar, bi_astar_d,
# id_astar, and id_qstar, and every solved trace must replay legally through puzzle.get_actions.
@pytest.mark.parametrize(
    "algorithm",
    ["astar", "astar_d", "bi_astar", "bi_astar_d", "id_astar", "id_qstar"],
)
def test_ec1_zero_cost_weight_solves_without_pq_nans(algorithm: str) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = SlidePuzzle(size=3)
        sc, st = puzzle.get_inits(jax.random.PRNGKey(0))
        if algorithm in ("id_astar", "id_qstar"):
            # Use a compact 2-move board for fast CPU IDA*/IDQ* greedy check.
            sc = puzzle.get_solve_config()
            st = puzzle.State.from_unpacked(
                board=jnp.array([1, 2, 3, 4, 0, 6, 7, 5, 8], dtype=jnp.uint8)
            )
        h = SlidePuzzleHeuristic(puzzle)
        spec = SearchBuildSpec(cost_weight=0.0, max_path_len=16, warmup_inputs=(sc, st))

        builders = {
            "astar": lambda: astar_builder(puzzle, h, batch_size=8, max_nodes=2048, spec=spec),
            "astar_d": lambda: astar_d_builder(puzzle, h, batch_size=8, max_nodes=2048, spec=spec),
            "bi_astar": lambda: bi_astar_builder(
                puzzle, h, batch_size=8, max_nodes=2048, spec=spec
            ),
            "bi_astar_d": lambda: bi_astar_d_builder(
                puzzle, h, batch_size=8, max_nodes=2048, spec=spec
            ),
            "id_astar": lambda: id_astar_builder(puzzle, h, batch_size=8, max_nodes=256, spec=spec),
            "id_qstar": lambda: id_qstar_builder(
                puzzle, QFromHeuristic(h), batch_size=8, max_nodes=256, spec=spec
            ),
        }
        res = builders[algorithm]()(sc, st)
        assert bool(res.solved), f"{algorithm} failed to solve under cost_weight=0.0"

        # Check BOTH key_store AND key_buffer of every priority queue for NaN pollution.
        queues = []
        if hasattr(res, "priority_queue"):
            queues.append(res.priority_queue)
        if hasattr(res, "forward"):
            queues.extend([res.forward.priority_queue, res.backward.priority_queue])
        for pq in queues:
            assert int(jnp.sum(jnp.isnan(pq.key_store))) == 0
            assert int(jnp.sum(jnp.isnan(pq.key_buffer))) == 0

        trace = res.to_solution_trace(puzzle=puzzle)
        replayed = replay_solution_trace(puzzle, sc, st, trace)
        assert float(res.solved_cost) == pytest.approx(replayed, abs=1e-5)


# Author: tinker495.
# Bidirectional search with terminate_on_first_solution=False must initialize root dist to 0,
# incorporate priority_queue.min_key in get_min_f_value, and find the optimal cost-4 path
# even when a suboptimal cost-10 meeting is encountered first.
def test_ec14_bidirectional_min_f_and_optimal_shortcut_via_pq() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        edges = [(0, 3, 10.0), (0, 1, 1.0), (1, 2, 1.0), (2, 3, 2.0)]
        puzzle = MicroGraphPuzzle(
            num_nodes=4, edges=edges, start_node=0, goal_node=3, reversible=False
        )
        sc = puzzle.make_solve_config(3)
        start = puzzle.make_state(0)
        oracle_cost = dijkstra_shortest_cost(4, edges, 0, 3, reversible=False)
        assert oracle_cost == 4.0

        # Direct unit check: root dist is initialized so iter-0 min_f == 0 (not +inf),
        # and a cheaper queued PQ key (2.0) lowers get_min_f_value below current batch cost (10.0).
        bi_res = build_bi_search_result(
            lambda: EagerSearchResult.build(
                puzzle.State, 2, 32, puzzle.action_size, jnp.inf, min_expand_states=1
            )
        )
        ff, fc, _, bf, bc, _ = initialize_bi_loop_common(bi_res, puzzle, sc, start)
        assert float(get_min_f_value(bi_res.forward, fc, ff, 1.0)) == 0.0
        assert float(get_min_f_value(bi_res.backward, bc, bf, 1.0)) == 0.0

        high_current = fc.replace(cost=jnp.array([10.0, jnp.inf], dtype=fc.cost.dtype))
        bi_res.forward.priority_queue = bi_res.forward.priority_queue.insert(
            jnp.array([2.0, jnp.inf], dtype=jnp.float16), fc
        )
        assert float(get_min_f_value(bi_res.forward, high_current, ff, 1.0)) == pytest.approx(
            2.0, abs=1e-5
        )

        # End-to-end bi_astar with terminate_on_first_solution=False finds optimal cost 4.0.
        search = bi_astar_builder(
            puzzle,
            ZeroMicroHeuristic(puzzle),
            batch_size=2,
            max_nodes=32,
            spec=SearchBuildSpec(cost_weight=1.0, warmup_inputs=(sc, start)),
            terminate_on_first_solution=False,
        )
        res = search(sc, start)
        assert bool(res.solved)
        trace = res.to_solution_trace(puzzle=puzzle)
        assert replay_solution_trace(puzzle, sc, start, trace) == pytest.approx(
            oracle_cost, abs=1e-5
        )
        assert float(res.solved_cost) == pytest.approx(oracle_cost, abs=1e-5)


# Author: tinker495.
# compile_search_builder / warmup_search_fn must compile jitted search functions via
# .lower().compile() without executing a single runtime search loop on non-goal default states,
# and must invoke non-.lower callables at most once.
def test_ec17_compile_search_builder_is_compile_only_and_non_lower_runs_once() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        # Disconnected default state (node 0) vs goal (node 1) with large max_nodes=50_000:
        # if warmup executed the search body, the host callback would fire during builder init.
        puzzle = MicroGraphPuzzle(
            num_nodes=2, edges=[], start_node=0, goal_node=1, reversible=False
        )
        runtime_calls = 0

        def _record_runtime_call() -> None:
            nonlocal runtime_calls
            runtime_calls += 1

        def _body(solve_config, state):
            del solve_config
            jax.debug.callback(_record_runtime_call)
            return state.node + jnp.int32(1)

        compiled = compile_search_builder(_body, puzzle, show_compile_time=False)
        jax.effects_barrier()
        assert runtime_calls == 0, "compile_search_builder executed search body during warmup"

        out = compiled(puzzle.make_solve_config(1), puzzle.make_state(0))
        out.block_until_ready()
        jax.effects_barrier()
        assert runtime_calls == 1

        # Plain callable without .lower must be called exactly once (not twice).
        plain_calls = 0

        def _plain(x):
            nonlocal plain_calls
            plain_calls += 1
            return x + jnp.int32(1)

        warmup_search_fn(_plain, jnp.int32(3))
        assert plain_calls == 1


# Author: tinker495.
# HLGHead.train_loss must bound its Newton shift and guard the truncated CDF normalizer z so
# boundary targets across extreme sigmas (0.05..5.0) always produce finite probabilities
# summing to 1.0 (verified independently via zero-logit cross-entropy), finite loss, and
# finite gradients without overshooting across the support.
@pytest.mark.parametrize("sigma", [0.05, 0.1, 0.25, 0.5, 1.5, 5.0])
def test_ec18_hlg_head_clamped_newton_step_finite_probs_and_grads(sigma: float) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        head = HLGHead(categorial_n=100, vmin=-1.0, vmax=30.0, sigma=sigma)
        targets = jnp.array([-5.0, 0.0, 29.85, 100.0], dtype=jnp.float32)
        logits = jnp.zeros((4, 1, 100), dtype=jnp.float32)

        # At zero logits, softmax_cross_entropy(0, p) == sum(p) * log(N). Checking each row
        # independently proves target_probs sums to 1.0 (Optax CE grad inversion alone hides
        # unnormalized sums because d/dl SCE(0, p) = (softmax(0) * sum(p) - p) / B).
        sce_rows, _ = head.train_loss(logits, targets, None, "mse", None)
        np.testing.assert_allclose(
            np.asarray(sce_rows, dtype=np.float64),
            np.full(targets.shape[0], np.log(head.categorial_n)),
            atol=1e-4,
        )

        def loss_fn(lg: jax.Array) -> jax.Array:
            sce, _ = head.train_loss(lg, targets, None, "mse", None)
            return jnp.mean(sce)

        loss_val, grad_logits = jax.value_and_grad(loss_fn)(logits)
        assert np.isfinite(float(loss_val))
        assert np.all(np.isfinite(np.asarray(grad_logits)))

        # With sum(p) == 1.0 verified above, zero-logit CE gradient recovers exact target_probs:
        # d/d(logits) mean(SCE(0, p)) = (softmax(0) - p) / B  =>  p = 1/N - B * grad.
        target_probs = (1.0 / 100.0) - 4.0 * np.asarray(grad_logits[:, 0, :], dtype=np.float64)
        assert np.all(np.isfinite(target_probs))
        assert np.all(target_probs >= -1e-6)
        np.testing.assert_allclose(np.sum(target_probs, axis=-1), np.ones(4), atol=1e-4)

        # Bounded Newton step must keep expectation near the boundary target (never jumping to +5.77 or +30).
        _, centers, _ = head._support()
        centers_1d = centers.reshape(-1)
        expectations = target_probs @ centers_1d
        assert expectations[0] < 1.5, f"Low-boundary target overshot to {expectations[0]}"
        assert expectations[2] > 27.0, f"High-boundary target overshot to {expectations[2]}"


# Author: tinker495.
# Truncated-Gaussian mean matching requires the shifted Gaussian center mu to move outside
# [vmin, vmax] for targets near the upper support boundary. Clamping mu to [vmin, vmax]
# collapses distinct boundary targets (e.g., sigma=1.5: 29.7 vs 29.8; sigma=5.0: 29.0 vs 29.5)
# onto identical label distributions; a sigma-aware bound must preserve distinctness and accuracy.
@pytest.mark.parametrize(
    ("sigma", "t_low", "t_high", "max_err_low", "max_err_high"),
    [
        (1.5, 29.7, 29.8, 0.06, 0.10),
        (5.0, 29.0, 29.5, 0.16, 0.35),
    ],
)
def test_ec18_hlg_head_preserves_distinct_upper_boundary_targets(
    sigma: float,
    t_low: float,
    t_high: float,
    max_err_low: float,
    max_err_high: float,
) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        head = HLGHead(categorial_n=100, vmin=-1.0, vmax=30.0, sigma=sigma)
        targets = jnp.array([t_low, t_high], dtype=jnp.float32)
        logits = jnp.zeros((2, 1, 100), dtype=jnp.float32)

        sce_rows, _ = head.train_loss(logits, targets, None, "mse", None)
        np.testing.assert_allclose(
            np.asarray(sce_rows, dtype=np.float64),
            np.full(2, np.log(head.categorial_n)),
            atol=1e-4,
        )

        def loss_fn(lg: jax.Array) -> jax.Array:
            sce, _ = head.train_loss(lg, targets, None, "mse", None)
            return jnp.mean(sce)

        _, grad_logits = jax.value_and_grad(loss_fn)(logits)
        target_probs = (1.0 / 100.0) - 2.0 * np.asarray(grad_logits[:, 0, :], dtype=np.float64)
        assert np.all(np.isfinite(target_probs))
        assert np.all(target_probs >= -1e-6)
        np.testing.assert_allclose(np.sum(target_probs, axis=-1), np.ones(2), atol=1e-4)

        assert np.max(np.abs(target_probs[0] - target_probs[1])) > 0.05, (
            f"Upper-boundary targets {t_low} and {t_high} collapsed at sigma={sigma}"
        )
        _, centers, _ = head._support()
        expectations = target_probs @ centers.reshape(-1)
        assert expectations[0] < expectations[1]
        assert abs(expectations[0] - t_low) < max_err_low, (
            f"Expected mean near {t_low}, got {expectations[0]} at sigma={sigma}"
        )
        assert abs(expectations[1] - t_high) < max_err_high, (
            f"Expected mean near {t_high}, got {expectations[1]} at sigma={sigma}"
        )


# Author: tinker495.
# flatten_scanned_paths must offset both parent_indices and trajectory_indices per scanned
# chunk while preserving -1 sentinels so concatenated scan chunks never alias trajectory IDs.
def test_flatten_scanned_paths_offsets_parent_and_trajectory_indices() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        parent_indices = jnp.array(
            [
                [-1, 0, -1, 2],
                [-1, 0, -1, 2],
                [-1, 0, -1, 2],
            ],
            dtype=jnp.int32,
        )
        trajectory_indices = jnp.array(
            [
                [0, 0, 1, 1],
                [0, 0, 1, 1],
                [0, 0, 1, -1],
            ],
            dtype=jnp.int32,
        )
        values = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)

        flat = flatten_scanned_paths(
            {
                "parent_indices": parent_indices,
                "trajectory_indices": trajectory_indices,
                "move_costs": values,
            },
            dataset_size=12,
        )
        assert flat["parent_indices"].tolist() == [-1, 0, -1, 2, -1, 4, -1, 6, -1, 8, -1, 10]
        assert flat["trajectory_indices"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, -1]

        truncated = flatten_scanned_paths(
            {"parent_indices": parent_indices, "trajectory_indices": trajectory_indices},
            dataset_size=6,
        )
        assert truncated["parent_indices"].tolist() == [-1, 0, -1, 2, -1, 4]
        assert truncated["trajectory_indices"].tolist() == [0, 0, 1, 1, 2, 2]
