"""Trajectory forward-consistency loss specifications requested and approved by tinker495."""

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
from neural_util.basemodel.resmlp import ResMLPModel
from neural_util.blueprint import ResMLPSpec
from neural_util.heads import HLGHead, ScalarHead
from qfunction.neuralq.target_dataset_builder import get_qfunction_dataset_builder
from train_util.distance_train_builder import distance_train_builder
from train_util.sampling import minibatch_datasets
from train_util.train_logs import TrainLogInfo
from train_util.train_state import TrainStateExtended
from train_util.util import forward_consistency_loss


def _preproc_board(_sc, st):
    return st.board_unpacked.astype(jnp.float32)


def _tiny_resmlp(*, head, action_size: int) -> ResMLPModel:
    return ResMLPModel(
        cfg=ResMLPSpec(
            Res_N=1,
            initial_dim=16,
            hidden_N=1,
            hidden_dim=16,
            norm_fn="layer",
        ),
        head=head,
        action_size=action_size,
    )


# Author: tinker495.
# consistency_loss_weight must accept non-negative finite values (including 0.0 to
# disable), reject negative/non-finite values, and fail fast when paired with triangular
# hindsight sampling (whose parent_indices are all -1).
def test_consistency_loss_option_validation() -> None:
    assert DistTrainOptions(consistency_loss_weight=0.0).consistency_loss_weight == 0.0
    assert DistTrainOptions(consistency_loss_weight=0.1).consistency_loss_weight == 0.1

    for bad_weight in (-0.1, float("inf"), float("-inf"), math.nan):
        with pytest.raises(ValidationError):
            DistTrainOptions(consistency_loss_weight=bad_weight)

    with pytest.raises(ValidationError, match="using_triangular_sampling"):
        DistTrainOptions(consistency_loss_weight=0.1, using_triangular_sampling=True)


# Author: tinker495.
# Disjoint-pair minibatching must keep adjacent (parent, child) rows together in every
# minibatch without extra forward passes, cover both parities across RNG keys, and reject
# odd minibatch sizes or datasets with fewer than 2 rows.
def test_paired_minibatch_datasets_preserves_adjacent_pairs_and_both_parities() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        idx = jnp.arange(16, dtype=jnp.int32)
        seen_even_parity = False
        seen_odd_parity = False

        for seed in range(20):
            (batched_idx,) = minibatch_datasets(
                idx,
                data_size=16,
                batch_size=2,
                minibatch_size=8,
                key=jax.random.PRNGKey(seed),
                paired_edges=True,
            )
            arr = np.asarray(batched_idx)
            assert arr.shape == (2, 8)
            parents = arr[:, 0::2]
            children = arr[:, 1::2]
            np.testing.assert_array_equal(children, parents + 1)
            if np.any(parents % 2 == 0):
                seen_even_parity = True
            if np.any(parents % 2 == 1):
                seen_odd_parity = True

        assert seen_even_parity and seen_odd_parity

        with pytest.raises(ValueError, match="even"):
            minibatch_datasets(
                idx,
                data_size=16,
                batch_size=2,
                minibatch_size=7,
                key=jax.random.PRNGKey(0),
                paired_edges=True,
            )
        with pytest.raises(ValueError, match="data_size"):
            minibatch_datasets(
                jnp.arange(1, dtype=jnp.int32),
                data_size=1,
                batch_size=1,
                minibatch_size=2,
                key=jax.random.PRNGKey(0),
                paired_edges=True,
            )


# Author: tinker495.
# Forward consistency loss max(0, V(child) - V(parent) - c)^2 must flow two-sided
# gradients (pulling child down and depressed parent up), mask trajectory boundaries,
# ignore extreme invalid Q-values, and avoid NaN gradients on dead-end Q rows.
def test_forward_consistency_loss_two_sided_gradients_and_q_masking() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        # Pair 0 (valid, violated): parent=1.0, child=3.5, cost=1.0 -> viol=1.5, sq=2.25
        # Pair 1 (valid, satisfied): parent=2.0, child=2.5, cost=1.0 -> viol=0.0
        # Pair 2 (boundary edge_is_prev=False, huge gap): masked out!
        values = jnp.array([[1.0], [3.5], [2.0], [2.5], [0.0], [9.0]], dtype=jnp.float32)
        edge_cost = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=jnp.float32)
        edge_is_prev = jnp.array([False, True, False, True, False, False], dtype=jnp.bool_)

        loss_val, grads = jax.value_and_grad(
            lambda v: forward_consistency_loss(v, edge_cost, edge_is_prev)
        )(values)
        # 2 valid pairs -> (1.5^2 + 0^2) / 2 = 1.125
        assert float(loss_val) == pytest.approx(1.125, rel=1e-5)
        grad_arr = np.asarray(grads).reshape(-1)
        assert grad_arr[0] < 0.0  # parent pulled UP
        assert grad_arr[1] > 0.0  # child pulled DOWN
        assert grad_arr[0] == pytest.approx(-grad_arr[1], rel=1e-5)
        np.testing.assert_allclose(grad_arr[2:], 0.0, atol=1e-6)

        # Q-learning: invalid action has -1e6 (must be ignored) and pair 1 has a dead-end row.
        q_vals = jnp.array(
            [
                [-1e6, 1.0, 2.0],  # parent valid min = 1.0
                [-1e6, 3.0, 4.0],  # child valid min = 3.0 -> viol = 3.0 - 1.0 - 1.0 = 1.0
                [5.0, 6.0, 7.0],  # dead-end parent (all False)
                [1.0, 2.0, 3.0],  # child of dead-end
            ],
            dtype=jnp.float32,
        )
        valid_action_mask = jnp.array(
            [
                [False, True, True],
                [False, True, True],
                [False, False, False],
                [True, True, True],
            ],
            dtype=jnp.bool_,
        )
        q_cost = jnp.array([0.0, 1.0, 0.0, 1.0], dtype=jnp.float32)
        q_prev = jnp.array([False, True, False, True], dtype=jnp.bool_)

        q_loss, q_grads = jax.value_and_grad(
            lambda q: forward_consistency_loss(
                q, q_cost, q_prev, valid_action_mask=valid_action_mask
            )
        )(q_vals)
        assert float(q_loss) == pytest.approx(1.0, rel=1e-5)
        q_grad_arr = np.asarray(q_grads)
        assert np.all(np.isfinite(q_grad_arr))
        assert q_grad_arr[0, 0] == 0.0  # invalid action ignored
        assert q_grad_arr[0, 1] < 0.0  # parent min action pulled UP
        assert q_grad_arr[1, 1] > 0.0  # child min action pulled DOWN
        np.testing.assert_allclose(q_grad_arr[2:], 0.0, atol=1e-6)


# Author: tinker495.
# End-to-end DAVI and Q-learning pipelines (both ScalarHead and HLGHead) must omit edge
# arrays when consistency_loss_weight == 0.0 and train cleanly with Losses/consistency
# logged when consistency_loss_weight > 0.0.
@pytest.mark.parametrize("head", [ScalarHead(), HLGHead(categorial_n=16, vmin=-1.0, vmax=10.0)])
@pytest.mark.parametrize("role", ["heuristic", "qfunction"])
def test_end_to_end_consistency_loss_for_scalar_and_hlg_heads(head, role: str) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = SlidePuzzle(size=3)
        action_size = 1 if role == "heuristic" else puzzle.action_size
        model = _tiny_resmlp(head=head, action_size=action_size)
        dummy_x = jnp.zeros((2, 9), dtype=jnp.float32)
        variables = model.init(jax.random.PRNGKey(0), dummy_x, training=False)
        tx = optax.adam(1e-3)
        state = TrainStateExtended.create(
            apply_fn=model.apply,
            params=variables["params"],
            tx=tx,
        )

        if role == "heuristic":
            builder_off = get_heuristic_dataset_builder(
                puzzle=puzzle,
                preproc_fn=_preproc_board,
                heuristic_model=model,
                dataset_size=16,
                k_max=4,
                dataset_minibatch_size=16,
                using_hindsight_target=False,
                n_devices=1,
                include_consistency_edges=False,
            )
            ds_off = builder_off(state, jax.random.PRNGKey(0), 0)
            assert "edge_cost" not in ds_off and "edge_is_prev" not in ds_off

            builder_on = get_heuristic_dataset_builder(
                puzzle=puzzle,
                preproc_fn=_preproc_board,
                heuristic_model=model,
                dataset_size=16,
                k_max=4,
                dataset_minibatch_size=16,
                using_hindsight_target=False,
                n_devices=1,
                include_consistency_edges=True,
            )
            ds_on = builder_on(state, jax.random.PRNGKey(0), 0)
            assert "edge_cost" in ds_on and "edge_is_prev" in ds_on
            target_keys = ("distance",)
        else:
            builder_off = get_qfunction_dataset_builder(
                puzzle=puzzle,
                preproc_fn=_preproc_board,
                q_model=model,
                dataset_size=16,
                k_max=4,
                dataset_minibatch_size=16,
                using_hindsight_target=False,
                n_devices=1,
                include_consistency_edges=False,
            )
            ds_off = builder_off(state, jax.random.PRNGKey(0), 0)
            assert "edge_cost" not in ds_off and "valid_action_mask" not in ds_off

            builder_on = get_qfunction_dataset_builder(
                puzzle=puzzle,
                preproc_fn=_preproc_board,
                q_model=model,
                dataset_size=16,
                k_max=4,
                dataset_minibatch_size=16,
                using_hindsight_target=False,
                n_devices=1,
                include_consistency_edges=True,
            )
            ds_on = builder_on(state, jax.random.PRNGKey(0), 0)
            assert "edge_cost" in ds_on and "edge_is_prev" in ds_on and "valid_action_mask" in ds_on
            target_keys = ("distance", "action")

        train_fn = distance_train_builder(
            minibatch_size=8,
            model=model,
            optimizer=tx,
            preproc_fn=_preproc_board,
            target_keys=target_keys,
            n_devices=1,
            consistency_loss_weight=0.1,
        )
        new_state, loss, log_infos, _ = train_fn(jax.random.PRNGKey(1), ds_on, state)
        assert math.isfinite(float(loss))
        leaves = jax.tree_util.tree_leaves(log_infos, is_leaf=lambda v: isinstance(v, TrainLogInfo))
        cons_info = next((info for info in leaves if info.name == "Losses/consistency"), None)
        assert cons_info is not None
        assert math.isfinite(float(cons_info.mean))
        assert int(new_state.step) == 2
