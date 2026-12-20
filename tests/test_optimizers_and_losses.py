"""Optimizer, loss, Boltzmann action selection, and TrainState target-update contracts.

Author: tinker495.
Verifies all 12 registered optimizers on a mixed-shape convex quadratic, custom stacked Muon
vs. unstacked parity (with and without NorMuon), weight-decay masking, NorMuon Frobenius norm
invariance, apply_if_finite NaN skipping, schedule_free eval params, all 5 analytical losses,
Boltzmann distribution validity under +inf masks, and soft/hard target updates.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from train_util.losses import (
    asymmetric_huber_loss,
    asymmetric_logcosh_loss,
    huber_loss,
    logcosh_loss,
    loss_from_diff,
)
from train_util.optimizer import (
    OPTIMIZERS,
    _batch_same_shape_muon,
    _decay_weight_mask,
    _muon_dimension_numbers,
    _scale_by_normuon,
    get_eval_params,
    get_learning_rate,
    get_skipped_nonfinite_steps,
    setup_optimizer,
)
from train_util.train_state import TrainStateExtended, hard_update_target, soft_update_target
from train_util.util import boltzmann_action_selection


def _make_mixed_params(seed: int = 0) -> dict:
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 6)
    return {
        "w1": jax.random.normal(keys[0], (8, 8), dtype=jnp.float32),
        "w2": jax.random.normal(keys[1], (8, 8), dtype=jnp.float32),
        "conv": jax.random.normal(keys[2], (3, 3, 4, 8), dtype=jnp.float32),
        "bias": jax.random.normal(keys[3], (8,), dtype=jnp.float32),
        "final_dense": {"kernel": jax.random.normal(keys[4], (8, 4), dtype=jnp.float32)},
        "batch_stats": {"mean": jax.random.normal(keys[5], (8,), dtype=jnp.float32)},
    }


def _quadratic_loss(params: dict, target: dict) -> jax.Array:
    sq_terms = jax.tree_util.tree_leaves(
        jax.tree_util.tree_map(lambda p, t: 0.5 * jnp.sum((p - t) ** 2), params, target)
    )
    return sum(sq_terms, start=jnp.float32(0.0))


# Author: tinker495.
# Every registered optimizer in train_util.optimizer.OPTIMIZERS (all 12/12) must accept a
# mixed PyTree (2D, 4D, 1D, final_dense, batch_stats), emit finite updates, and strictly
# reduce a convex quadratic objective.
@pytest.mark.parametrize("optimizer_name", sorted(OPTIMIZERS.keys()))
def test_all_twelve_optimizers_reduce_mixed_pytree_quadratic(optimizer_name: str) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        params = _make_mixed_params(seed=0)
        target = _make_mixed_params(seed=1)
        tx, opt_state = setup_optimizer(
            params,
            steps=30,
            one_iter_size=1,
            optimizer_name=optimizer_name,
            lr_init=5e-2,
            weight_decay_size=0.0,
            lr_schedule="constant",
        )

        @jax.jit
        def _run_steps(p, st):
            def _body(carry, _):
                cur_p, cur_st = carry
                grads = jax.grad(_quadratic_loss)(cur_p, target)
                updates, next_st = tx.update(grads, cur_st, cur_p)
                next_p = optax.apply_updates(cur_p, updates)
                return (next_p, next_st), None

            (final_p, final_st), _ = jax.lax.scan(_body, (p, st), None, length=25)
            return final_p, final_st

        init_loss = float(_quadratic_loss(params, target))
        final_params, final_state = _run_steps(params, opt_state)
        eval_params = get_eval_params(final_state, final_params)
        for leaf in jax.tree_util.tree_leaves(eval_params):
            assert np.all(np.isfinite(np.asarray(leaf)))
        final_loss = float(_quadratic_loss(eval_params, target))
        assert final_loss < init_loss, (
            f"{optimizer_name} failed to decrease quadratic loss ({init_loss} -> {final_loss})"
        )
        assert math.isfinite(float(get_learning_rate(final_state)))


# Author: tinker495.
# _batch_same_shape_muon stacks identical-shape Muon leaves along a leading batch axis to
# fuse Newton-Schulz matmuls; its updates must match unstacked per-leaf execution closely for
# both normuon=True and normuon=False.
@pytest.mark.parametrize("normuon", [False, True])
def test_batch_same_shape_muon_matches_unstacked_parity(normuon: bool) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        params = {
            "layer0": jax.random.normal(jax.random.PRNGKey(10), (8, 8), dtype=jnp.float32),
            "layer1": jax.random.normal(jax.random.PRNGKey(11), (8, 8), dtype=jnp.float32),
            "layer2": jax.random.normal(jax.random.PRNGKey(12), (8, 6), dtype=jnp.float32),
        }

        def make_muon_tx(dim_nums, wd_mask):
            if not normuon:
                return optax.contrib.muon(
                    learning_rate=0.05,
                    ns_steps=4,
                    beta=0.85,
                    weight_decay=0.01,
                    weight_decay_mask=wd_mask,
                    muon_weight_dimension_numbers=dim_nums,
                )
            return optax.chain(
                optax.contrib.muon(
                    learning_rate=1.0,
                    ns_steps=4,
                    beta=0.85,
                    weight_decay=0.0,
                    weight_decay_mask=None,
                    muon_weight_dimension_numbers=dim_nums,
                ),
                _scale_by_normuon(beta2=0.95, eps=1e-10, dim_nums=dim_nums),
                optax.add_decayed_weights(-0.01, wd_mask),
                optax.scale_by_learning_rate(0.05, flip_sign=False),
            )

        stacked_tx = _batch_same_shape_muon(
            make_muon_tx, dim_nums_fn=_muon_dimension_numbers, wd_mask=_decay_weight_mask
        )
        unstacked_tx = make_muon_tx(_muon_dimension_numbers, _decay_weight_mask)

        st_stacked = stacked_tx.init(params)
        st_unstacked = unstacked_tx.init(params)
        p_stacked = params
        p_unstacked = params

        for step in range(4):
            keys = jax.random.split(jax.random.PRNGKey(100 + step), 3)
            grads = {
                "layer0": jax.random.normal(keys[0], (8, 8), dtype=jnp.float32),
                "layer1": jax.random.normal(keys[1], (8, 8), dtype=jnp.float32),
                "layer2": jax.random.normal(keys[2], (8, 6), dtype=jnp.float32),
            }
            u_s, st_stacked = stacked_tx.update(grads, st_stacked, p_stacked)
            u_u, st_unstacked = unstacked_tx.update(grads, st_unstacked, p_unstacked)
            p_stacked = optax.apply_updates(p_stacked, u_s)
            p_unstacked = optax.apply_updates(p_unstacked, u_u)
            for k in params:
                np.testing.assert_allclose(
                    np.asarray(u_s[k]), np.asarray(u_u[k]), atol=1e-4, rtol=1e-4
                )


# Author: tinker495.
# Positive weight decay must strictly shrink zero-gradient 2D hidden weights while leaving
# 1D biases and batch_stats untouched via _decay_weight_mask across custom Muon/NorMuon and AdamW.
@pytest.mark.parametrize(
    ("opt_name", "opt_args"),
    [
        ("muon", {"normuon": True}),
        ("muon", {"normuon": False}),
        ("adam", None),
        ("schedule_free_adamw", None),
        ("rmsprop", None),
    ],
)
def test_positive_weight_decay_shrinks_2d_weights_and_spares_1d_and_batch_stats(
    opt_name: str, opt_args: dict | None
) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        params = {
            "w": jnp.ones((8, 8), dtype=jnp.float32) * 2.0,
            "bias": jnp.ones((8,), dtype=jnp.float32) * 2.0,
            "batch_stats": {"mean": jnp.ones((8, 8), dtype=jnp.float32) * 2.0},
        }
        zero_grads = jax.tree.map(jnp.zeros_like, params)
        tx, st = setup_optimizer(
            params,
            steps=5,
            one_iter_size=1,
            optimizer_name=opt_name,
            lr_init=0.1,
            weight_decay_size=0.1,
            lr_schedule="constant",
            optimizer_args=opt_args,
        )
        updates, st = tx.update(zero_grads, st, params)
        new_params = optax.apply_updates(params, updates)
        assert float(jnp.linalg.norm(new_params["w"])) < float(jnp.linalg.norm(params["w"]))
        np.testing.assert_allclose(np.asarray(new_params["bias"]), np.asarray(params["bias"]))
        np.testing.assert_allclose(
            np.asarray(new_params["batch_stats"]["mean"]),
            np.asarray(params["batch_stats"]["mean"]),
        )


# Author: tinker495.
# _scale_by_normuon must preserve the per-matrix Frobenius norm for both unstacked 2D matrices
# and leading-axis stacked (K, M, N) tensors while normalizing across neuron columns.
def test_scale_by_normuon_preserves_frobenius_norm() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        single = jax.random.normal(jax.random.PRNGKey(21), (8, 6), dtype=jnp.float32) * jnp.arange(
            1, 7, dtype=jnp.float32
        )
        stacked = jax.random.normal(jax.random.PRNGKey(22), (3, 8, 6), dtype=jnp.float32)
        tree = {"s": single, "k": stacked}
        dim_map = {
            "s": optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1),
            "k": optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=2),
        }
        tx = _scale_by_normuon(beta2=0.95, eps=1e-10, dim_nums=dim_map)
        st = tx.init(tree)
        out, _ = tx.update(tree, st, tree)
        np.testing.assert_allclose(
            float(jnp.linalg.norm(out["s"])), float(jnp.linalg.norm(single)), rtol=1e-5
        )
        for i in range(3):
            np.testing.assert_allclose(
                float(jnp.linalg.norm(out["k"][i])),
                float(jnp.linalg.norm(stacked[i])),
                rtol=1e-5,
            )


# Author: tinker495.
# setup_optimizer wraps optimizers in apply_if_finite so injected NaN gradients leave parameters
# unchanged and increment get_skipped_nonfinite_steps; schedule_free_adamw exposes distinct eval
# iterates via get_eval_params; prodigy initializes cleanly without aliasing donated params.
def test_apply_if_finite_schedule_free_and_prodigy_contracts() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        params = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
        tx, st = setup_optimizer(
            params, steps=5, one_iter_size=1, optimizer_name="adam", lr_init=0.05
        )
        assert int(get_skipped_nonfinite_steps(st)) == 0
        nan_grads = {"w": jnp.full((4, 4), jnp.nan, dtype=jnp.float32)}
        updates, st_after = tx.update(nan_grads, st, params)
        new_params = optax.apply_updates(params, updates)
        np.testing.assert_array_equal(np.asarray(new_params["w"]), np.asarray(params["w"]))
        assert int(get_skipped_nonfinite_steps(st_after)) == 1

        # schedule_free_adamw eval params differ from raw training iterate after updates.
        sf_tx, sf_st = setup_optimizer(
            params, steps=5, one_iter_size=1, optimizer_name="schedule_free_adamw", lr_init=0.1
        )
        sf_p = params
        for i in range(3):
            g = {"w": jnp.full((4, 4), float(i + 1), dtype=jnp.float32)}
            u, sf_st = sf_tx.update(g, sf_st, sf_p)
            sf_p = optax.apply_updates(sf_p, u)
        sf_eval = get_eval_params(sf_st, sf_p)
        assert not np.allclose(np.asarray(sf_eval["w"]), np.asarray(sf_p["w"]))

        # prodigy initializes cleanly and exposes positive finite estim_lr.
        _, pr_st = setup_optimizer(
            params, steps=5, one_iter_size=1, optimizer_name="prodigy", lr_init=1e-3
        )
        assert float(get_learning_rate(pr_st)) > 0.0


# Author: tinker495.
# All 5 distance losses in train_util.losses must match their closed-form mathematical
# definitions and enforce quantile asymmetry (overestimation penalized (1-tau)/tau times harder).
def test_all_five_losses_analytical_values_and_asymmetry() -> None:
    diffs = jnp.array([-2.0, -0.05, 0.0, 0.05, 2.0], dtype=jnp.float32)
    np.testing.assert_allclose(
        np.asarray(loss_from_diff(diffs, "mse")), np.asarray(diffs) ** 2, atol=1e-6
    )

    delta = 0.5
    d_np = np.asarray(diffs, dtype=np.float64)
    expected_huber = np.where(
        np.abs(d_np) <= delta, 0.5 * d_np**2, delta * (np.abs(d_np) - 0.5 * delta)
    )
    np.testing.assert_allclose(
        np.asarray(huber_loss(diffs, delta=delta)), expected_huber, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(loss_from_diff(diffs, "huber", {"huber_delta": delta})),
        expected_huber,
        atol=1e-6,
    )

    expected_logcosh = np.log(np.cosh(d_np))
    np.testing.assert_allclose(np.asarray(logcosh_loss(diffs)), expected_logcosh, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(loss_from_diff(diffs, "logcosh")), expected_logcosh, atol=1e-5
    )

    tau = 0.25
    # diff < 0 means prediction > target (overestimation) -> weight = 2 * |tau - 1| = 1.5;
    # diff > 0 means prediction < target (underestimation) -> weight = 2 * |tau - 0| = 0.5.
    asym_h = np.asarray(asymmetric_huber_loss(diffs, delta=delta, tau=tau))
    asym_l = np.asarray(asymmetric_logcosh_loss(diffs, tau=tau))
    assert asym_h[0] / asym_h[-1] == pytest.approx((1.0 - tau) / tau, rel=1e-5)
    assert asym_l[0] / asym_l[-1] == pytest.approx((1.0 - tau) / tau, rel=1e-5)
    np.testing.assert_allclose(
        np.asarray(
            loss_from_diff(diffs, "asymmetric_huber", {"huber_delta": delta, "asymmetric_tau": tau})
        ),
        asym_h,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(loss_from_diff(diffs, "asymmetric_logcosh", {"asymmetric_tau": tau})),
        asym_l,
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="Unsupported loss"):
        loss_from_diff(diffs, "not_a_loss")  # type: ignore[arg-type]


# Author: tinker495.
# boltzmann_action_selection must produce valid probability rows summing to 1, favor lower
# Q-values, zero out +inf invalid actions, and fall back to finite uniform probabilities when
# an entire row is +inf.
def test_boltzmann_action_selection_handles_finite_partial_inf_and_all_inf_rows() -> None:
    q = jnp.array(
        [
            [1.0, 3.0, 5.0],
            [jnp.inf, 2.0, 4.0],
            [jnp.inf, jnp.inf, jnp.inf],
        ],
        dtype=jnp.float32,
    )
    probs = np.asarray(boltzmann_action_selection(q, temperature=0.5, epsilon=0.1))
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(3), atol=1e-5)
    # Row 0: strictly prefers smaller cost-to-go Q.
    assert probs[0, 0] > probs[0, 1] > probs[0, 2]
    # Row 1: +inf invalid action gets 0 probability.
    assert probs[1, 0] == pytest.approx(0.0, abs=1e-7)
    assert probs[1, 1] > probs[1, 2]
    # Row 2: all-+inf falls back to uniform finite distribution.
    np.testing.assert_allclose(probs[2], np.full(3, 1.0 / 3.0), atol=1e-5)


# Author: tinker495.
# soft_update_target must Polyak-average online and target parameters with exact factor tau
# while copying batch_stats, and hard_update_target must copy online eval params exactly.
@pytest.mark.parametrize("donate", [False, True])
def test_train_state_soft_and_hard_target_updates(donate: bool) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        tx = optax.sgd(0.1)
        state = TrainStateExtended.create(
            apply_fn=None,
            params={"w": jnp.array([4.0, 8.0], dtype=jnp.float32)},
            tx=tx,
            batch_stats={"mean": jnp.array([10.0], dtype=jnp.float32)},
            target_params={"w": jnp.array([0.0, 0.0], dtype=jnp.float32)},
            target_batch_stats={"mean": jnp.array([1.0], dtype=jnp.float32)},
        )
        soft = soft_update_target(state, tau=0.25, donate=donate)
        np.testing.assert_allclose(np.asarray(soft.target_params["w"]), [1.0, 2.0], atol=1e-6)
        np.testing.assert_allclose(np.asarray(soft.target_batch_stats["mean"]), [10.0], atol=1e-6)

        hard = hard_update_target(soft, donate=donate)
        np.testing.assert_allclose(np.asarray(hard.target_params["w"]), [4.0, 8.0], atol=1e-6)
        np.testing.assert_allclose(np.asarray(hard.target_batch_stats["mean"]), [10.0], atol=1e-6)
