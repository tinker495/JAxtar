"""Diffusion upper-bound slack specifications requested and approved by tinker495."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import ValidationError
from puxle import SlidePuzzle

from config.pydantic_models import DistTrainOptions
from heuristic.neuralheuristic.target_dataset_builder import get_heuristic_dataset_builder
from qfunction.neuralq.target_dataset_builder import get_qfunction_dataset_builder
from train_util.train_state import TrainStateExtended


class _ConstHeuristicModel:
    supports_row_independent_inference = False

    def __init__(self, value: float) -> None:
        self.value = value

    def apply(self, params, x, training=False, rngs=None):
        del params, training, rngs
        return jnp.full((x.shape[0], 1), self.value, dtype=jnp.float32)


class _ConstQModel:
    def __init__(self, values: list[float]) -> None:
        self.values = jnp.asarray(values, dtype=jnp.float32)

    def apply(self, params, x, training=False, rngs=None):
        del params, training, rngs
        return jnp.broadcast_to(self.values[None, :], (x.shape[0], self.values.shape[0]))


def _preproc_board(_sc, st):
    return st.board_unpacked.astype(jnp.float32)


def _dummy_state() -> TrainStateExtended:
    import optax

    return TrainStateExtended.create(
        apply_fn=None,
        params={"w": jnp.array(0.0, dtype=jnp.float32)},
        tx=optax.sgd(0.1),
    )


# Author: tinker495.
# diffusion_cap_slack must accept non-negative finite values (including 0.0 to disable
# slack) and reject negative or non-finite values at the configuration boundary so
# invalid caps fail fast.
def test_diffusion_cap_slack_option_validation() -> None:
    assert DistTrainOptions(diffusion_cap_slack=0.0).diffusion_cap_slack == 0.0
    assert DistTrainOptions(diffusion_cap_slack=0.5).diffusion_cap_slack == 0.5

    for bad_value in (-0.1, float("inf"), float("-inf"), math.nan):
        with pytest.raises(ValidationError):
            DistTrainOptions(diffusion_cap_slack=bad_value)


# Author: tinker495.
# Hard-capping DAVI targets at exact diffusion distance truncates positive noise near
# the goal and creates downward bias. With diffusion_cap_slack > 0, small positive excess
# within slack must survive on depth >= 2 states while depth-1 goal neighbors anchor at 1.0
# without bootstrapping from h(goal), large excess clamps at diffusion + slack on
# depth >= 2 states, solved states stay at 0.0, and pure diffusion labels never add slack.
def test_heuristic_diffusion_cap_slack_preserves_small_excess_and_bounds_large_excess() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = SlidePuzzle(size=3)
        state = _dummy_state()

        def build(model_val: float, slack: float, label: str = "td"):
            runner = get_heuristic_dataset_builder(
                puzzle=puzzle,
                preproc_fn=_preproc_board,
                heuristic_model=_ConstHeuristicModel(model_val),
                dataset_size=16,
                k_max=4,
                dataset_minibatch_size=16,
                using_hindsight_target=False,
                n_devices=1,
                label=label,
                diffusion_cap_slack=slack,
            )
            return runner(state, jax.random.PRNGKey(0), 0)

        # Pure diffusion distance baseline (must not add slack).
        diff_0 = build(model_val=0.0, slack=0.0, label="diffusion")
        diff_slack = build(model_val=0.0, slack=0.5, label="diffusion")
        np.testing.assert_allclose(diff_0["distance"], diff_slack["distance"], atol=1e-6)

        solved = np.asarray(
            puzzle.batched_is_solved(
                diff_0["solve_config"], diff_0["state"], multi_solve_config=True
            )
        )
        diffusion_dist = np.asarray(diff_0["distance"])

        # Depth-1 goal neighbors anchor at 1.0; depth-2 states return 1 + 1.3 = 2.3 (0.3 above 2.0).
        td_hard = np.asarray(build(model_val=1.3, slack=0.0)["distance"])
        td_slack = np.asarray(build(model_val=1.3, slack=0.5)["distance"])
        depth1 = (~solved) & np.isclose(diffusion_dist, 1.0)
        depth2 = (~solved) & np.isclose(diffusion_dist, 2.0)
        depth_ge2 = (~solved) & (diffusion_dist >= 2.0 - 1e-5)
        assert np.any(depth1)
        assert np.any(depth2)
        np.testing.assert_allclose(td_hard[depth2], 2.0, atol=1e-5)
        np.testing.assert_allclose(td_slack[depth2], 2.3, atol=1e-5)

        # Model returns 10.0 -> depth-1 stays 1.0, depth >= 2 clamps at diffusion + 0.5, solved stays 0.0.
        td_huge = np.asarray(build(model_val=10.0, slack=0.5)["distance"])
        np.testing.assert_allclose(td_huge[solved], 0.0, atol=1e-6)
        np.testing.assert_allclose(td_huge[depth1], 1.0, atol=1e-5)
        np.testing.assert_allclose(td_huge[depth_ge2], diffusion_dist[depth_ge2] + 0.5, atol=1e-5)


# Author: tinker495.
# In Q-learning, diffusion_cap_slack must lift the upper cap to diffusion_q + slack on
# rows where the sampled action matches the trajectory action while leaving solved rows
# at 0.0 and leaving pure diffusion targets untouched.
def test_qfunction_diffusion_cap_slack_applies_to_td_and_preserves_solved_and_diffusion() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = SlidePuzzle(size=3)
        state = _dummy_state()

        def build(q_val: float, slack: float, label: str = "td"):
            runner = get_qfunction_dataset_builder(
                puzzle=puzzle,
                preproc_fn=_preproc_board,
                q_model=_ConstQModel([q_val] * puzzle.action_size),
                dataset_size=32,
                k_max=4,
                dataset_minibatch_size=32,
                using_hindsight_target=False,
                n_devices=1,
                label=label,
                diffusion_cap_slack=slack,
            )
            return runner(state, jax.random.PRNGKey(0), 0)

        diff_0 = np.asarray(build(q_val=0.0, slack=0.0, label="diffusion")["distance"]).reshape(-1)
        diff_s = np.asarray(build(q_val=0.0, slack=0.5, label="diffusion")["distance"]).reshape(-1)
        np.testing.assert_allclose(diff_0, diff_s, atol=1e-6)

        # Large Q=10.0 -> uncapped TD target is 11.0 (or 1.0 if next state is solved).
        # Any row capped by diffusion_q under slack=0.0 must rise by exactly +0.5 under slack=0.5.
        td_0 = np.asarray(build(q_val=10.0, slack=0.0)["distance"]).reshape(-1)
        td_s = np.asarray(build(q_val=10.0, slack=0.5)["distance"]).reshape(-1)
        capped_rows = (td_0 > 1.5) & (td_0 < 10.5)
        assert np.any(capped_rows), f"Expected at least one diffusion-capped row, got {td_0}"
        np.testing.assert_allclose(td_s[capped_rows] - td_0[capped_rows], 0.5, atol=1e-5)
