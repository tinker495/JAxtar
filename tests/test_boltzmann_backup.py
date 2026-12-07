"""Boltzmann-min and DBS Bellman backup specifications requested and approved by tinker495."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from pydantic import ValidationError
from puxle import SlidePuzzle

from config.pydantic_models import DistTrainOptions
from heuristic.neuralheuristic.target_dataset_builder import get_heuristic_dataset_builder
from qfunction.neuralq.target_dataset_builder import get_qfunction_dataset_builder
from train_util.train_state import TrainStateExtended
from train_util.util import boltzmann_min_backup, resolve_backup_temperature


def _preproc_board(_sc, st):
    return st.board_unpacked.astype(jnp.float32)


def _dummy_state() -> TrainStateExtended:
    return TrainStateExtended.create(
        apply_fn=None,
        params={"w": jnp.array(0.0, dtype=jnp.float32)},
        tx=optax.sgd(0.1),
    )


class _ActionIndexedQModel:
    def __init__(self, target_values: list[float], online_values: list[float]) -> None:
        self.target_values = jnp.asarray(target_values, dtype=jnp.float32)
        self.online_values = jnp.asarray(online_values, dtype=jnp.float32)

    def apply(self, params, x, training=False, rngs=None):
        del training, rngs
        vals = jnp.where(params["params"]["w"] > 0.5, self.online_values, self.target_values)
        return jnp.broadcast_to(vals[None, :], (x.shape[0], vals.shape[0]))


class _StateSumHeuristicModel:
    supports_row_independent_inference = False

    def apply(self, params, x, training=False, rngs=None):
        del params, training, rngs
        # Produce distinct neighbor scores well below diffusion upper bounds so
        # Boltzmann-min strictly exceeds hard min without hitting the diffusion cap.
        return (
            jnp.sum(x * jnp.arange(1, x.shape[-1] + 1, dtype=jnp.float32), axis=-1, keepdims=True)
            / 300.0
        )


# Author: tinker495.
# backup_temperature and backup_temperature_end must accept valid static/cooling configs
# (including 0.0 to disable Boltzmann backup) and fail fast on negative, non-finite,
# cooling-inverted, or end-without-start configs.
def test_backup_temperature_option_validation() -> None:
    disabled = DistTrainOptions(backup_temperature=0.0)
    assert disabled.backup_temperature == 0.0
    assert disabled.backup_temperature_end is None

    valid_dbs = DistTrainOptions(backup_temperature=0.5, backup_temperature_end=0.0)
    assert valid_dbs.backup_temperature == 0.5
    assert valid_dbs.backup_temperature_end == 0.0

    for kwargs in (
        {"backup_temperature": -0.1},
        {"backup_temperature": float("inf")},
        {"backup_temperature": math.nan},
        {"backup_temperature": 0.0, "backup_temperature_end": 0.0},
        {"backup_temperature": 0.0, "backup_temperature_end": 0.1},
        {"backup_temperature": 0.2, "backup_temperature_end": 0.5},
        {"backup_temperature": 0.5, "backup_temperature_end": -0.1},
    ):
        with pytest.raises(ValidationError):
            DistTrainOptions(**kwargs)


# Author: tinker495.
# boltzmann_min_backup must recover exact hard min (and Double DQN argmin indexing) at
# tau=0.0, stay within [min, mean] for tau>0 without NaN under inf invalid actions,
# support Double Expected SARSA via selection_values, and accept traced JAX scalars.
def test_boltzmann_min_backup_math_masks_and_double_expected_sarsa() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        values = jnp.array(
            [
                [1.0, 2.0, jnp.inf, 4.0],
                [3.0, 3.0, 3.0, 3.0],
                [jnp.inf, jnp.inf, jnp.inf, jnp.inf],
            ],
            dtype=jnp.float32,
        )
        valid_mask = jnp.isfinite(values)

        jitted = jax.jit(
            lambda vals, mask, temp, sel: boltzmann_min_backup(
                vals, mask, temp, axis=1, selection_values=sel
            )
        )

        # tau = 0.0 matches hard min exactly and returns inf when all actions are invalid.
        hard = np.asarray(jitted(values, valid_mask, jnp.float32(0.0), None))
        np.testing.assert_allclose(hard[:2], [1.0, 3.0], atol=1e-6)
        assert math.isinf(float(hard[2])) and hard[2] > 0.0

        # tau = 0.5 sits strictly between min (1.0) and mean (7/3) on row 0, exact on ties, no NaN.
        soft = np.asarray(jitted(values, valid_mask, jnp.float32(0.5), None))
        w0 = np.exp(-np.array([0.0, 1.0, 3.0]) / 0.5)
        w0 = w0 / np.sum(w0)
        expected_row0 = float(np.sum(w0 * np.array([1.0, 2.0, 4.0])))
        assert 1.0 < soft[0] < (1.0 + 2.0 + 4.0) / 3.0
        assert soft[0] == pytest.approx(expected_row0, rel=1e-5)
        assert soft[1] == pytest.approx(3.0, rel=1e-6)
        assert math.isinf(float(soft[2])) and soft[2] > 0.0

        # Double Expected SARSA: selection_values chooses weights, values supplies evaluated costs.
        sel = jnp.array(
            [
                [5.0, 1.0, jnp.inf, 2.0],
                [1.0, 2.0, 3.0, 4.0],
                [jnp.inf, jnp.inf, jnp.inf, jnp.inf],
            ],
            dtype=jnp.float32,
        )
        double_hard = np.asarray(jitted(values, valid_mask, jnp.float32(0.0), sel))
        # On row 0, argmin(sel) == index 1 -> values[0, 1] == 2.0.
        assert double_hard[0] == pytest.approx(2.0, rel=1e-6)

        double_soft = np.asarray(jitted(values, valid_mask, jnp.float32(1.0), sel))
        ws = np.exp(-np.array([4.0, 0.0, 1.0]) / 1.0)
        ws = ws / np.sum(ws)
        expected_double_row0 = float(np.sum(ws * np.array([1.0, 2.0, 4.0])))
        assert double_soft[0] == pytest.approx(expected_double_row0, rel=1e-5)


# Author: tinker495.
# DBS annealing must stay constant when end_temperature is None and anneal linearly across
# the TD phase (starting after warmup_steps in warmup_td) without dividing by zero on 1 step.
def test_resolve_backup_temperature_schedule() -> None:
    assert (
        resolve_backup_temperature(
            step=2, total_steps=5, start_temperature=0.4, end_temperature=None, warmup_steps=0
        )
        == 0.4
    )
    # Warmup of 2 steps out of 5 -> TD phase is steps 2, 3, 4 (3 steps -> progress 0.0, 0.5, 1.0).
    assert resolve_backup_temperature(
        step=2, total_steps=5, start_temperature=0.5, end_temperature=0.1, warmup_steps=2
    ) == pytest.approx(0.5)
    assert resolve_backup_temperature(
        step=3, total_steps=5, start_temperature=0.5, end_temperature=0.1, warmup_steps=2
    ) == pytest.approx(0.3)
    assert resolve_backup_temperature(
        step=4, total_steps=5, start_temperature=0.5, end_temperature=0.1, warmup_steps=2
    ) == pytest.approx(0.1)
    assert resolve_backup_temperature(
        step=0, total_steps=1, start_temperature=0.5, end_temperature=0.1, warmup_steps=0
    ) == pytest.approx(0.5)


# Author: tinker495.
# End-to-end DAVI and Q-learning dataset builders must accept traced backup_temperature
# without recompiling across DBS steps, lifting backup targets >= hard min.
def test_dataset_builders_apply_boltzmann_backup_above_hard_min() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = SlidePuzzle(size=3)
        state = _dummy_state()
        key = jax.random.PRNGKey(0)

        h_runner = get_heuristic_dataset_builder(
            puzzle=puzzle,
            preproc_fn=_preproc_board,
            heuristic_model=_StateSumHeuristicModel(),
            dataset_size=16,
            k_max=4,
            dataset_minibatch_size=16,
            using_hindsight_target=False,
            n_devices=1,
            label="td",
        )
        h_hard = np.asarray(h_runner(state, key, 0, backup_temperature=0.0)["distance"])
        h_soft = np.asarray(h_runner(state, key, 0, backup_temperature=1.0)["distance"])
        assert np.all(h_soft >= h_hard - 1e-5)
        assert float(np.mean(h_soft)) > float(np.mean(h_hard))

        online_state = state.replace(params={"w": jnp.array(1.0, dtype=jnp.float32)})
        q_runner = get_qfunction_dataset_builder(
            puzzle=puzzle,
            preproc_fn=_preproc_board,
            q_model=_ActionIndexedQModel([0.2, 0.8, 1.4, 2.0], [0.2, 0.8, 1.4, 2.0]),
            dataset_size=32,
            k_max=4,
            dataset_minibatch_size=32,
            using_hindsight_target=False,
            n_devices=1,
            use_double_dqn=True,
            label="td",
        )
        q_hard = np.asarray(q_runner(online_state, key, 0, backup_temperature=0.0)["distance"])
        q_soft = np.asarray(q_runner(online_state, key, 0, backup_temperature=1.0)["distance"])
        assert np.all(q_soft >= q_hard - 1e-5)
        assert float(np.mean(q_soft)) > float(np.mean(q_hard))
