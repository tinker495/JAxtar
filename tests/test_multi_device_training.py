"""Multi-device distance-training contract specifications requested and approved by tinker495."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from cli.train_commands.dist_train_command import (
    _resolve_per_device_batch_sizes,
    _should_sync_warmup_transition,
)
from train_util.optimizer import get_learning_rate, setup_optimizer


# Author: tinker495.
# Global dataset_batch_size and train_minibatch_size must shard evenly across active
# devices so 1-device and N-device runs preserve steps per target wave, total waves,
# and effective global batch size without silently truncating remainders.
def test_resolve_per_device_batch_sizes_shards_evenly_and_rejects_remainders() -> None:
    assert _resolve_per_device_batch_sizes(64, 16, n_devices=1) == (64, 16)
    assert _resolve_per_device_batch_sizes(64, 16, n_devices=2) == (32, 8)
    assert _resolve_per_device_batch_sizes(64, 16, n_devices=4) == (16, 4)

    with pytest.raises(ValueError, match="dataset_batch_size"):
        _resolve_per_device_batch_sizes(65, 16, n_devices=2)
    with pytest.raises(ValueError, match="train_minibatch_size"):
        _resolve_per_device_batch_sizes(64, 10, n_devices=4)


# Author: tinker495.
# In warmup_td, target_params must synchronize with the latest diffusion-trained weights
# on the final diffusion iteration so the first TD iteration does not bootstrap from a
# stale target snapshot. Other labels and non-boundary iterations must not force-sync.
def test_should_sync_warmup_transition_only_at_final_diffusion_step() -> None:
    assert not _should_sync_warmup_transition("warmup_td", iteration=0, diffusion_warmup_steps=3)
    assert not _should_sync_warmup_transition("warmup_td", iteration=1, diffusion_warmup_steps=3)
    assert _should_sync_warmup_transition("warmup_td", iteration=2, diffusion_warmup_steps=3)
    assert not _should_sync_warmup_transition("warmup_td", iteration=3, diffusion_warmup_steps=3)
    assert not _should_sync_warmup_transition("td", iteration=0, diffusion_warmup_steps=0)
    assert not _should_sync_warmup_transition("diffusion", iteration=2, diffusion_warmup_steps=3)


# Author: tinker495.
# With global minibatch sharding and pmean gradient averaging across devices, the
# optimizer must use lr_init directly rather than scaling peak_lr by device count.
def test_setup_optimizer_uses_unscaled_learning_rate() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        params = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
        _, opt_state = setup_optimizer(
            params,
            steps=1,
            one_iter_size=1,
            optimizer_name="adam",
            lr_init=1e-3,
            lr_schedule="constant",
        )
        assert float(get_learning_rate(opt_state)) == pytest.approx(1e-3, rel=1e-6)


# Author: tinker495.
# Running distance_train_builder across 2 sharded devices with pmean must produce the
# exact same parameter update as 1 device over the same global minibatch, verifying
# true data-parallel equivalence instead of psum-inflated gradients.
def test_two_device_pmean_matches_single_device_global_minibatch() -> None:
    script = """
import jax
import jax.numpy as jnp
import optax
import train_util.distance_train_builder as builder_mod
from train_util.train_state import TrainStateExtended

assert jax.local_device_count() == 2

def fake_build_loss(_model, _preproc_fn, _loss_type, _loss_args, n_devices=1):
    del n_devices
    def loss_fn(params, batch_stats, solve_configs, states, target, key):
        del solve_configs, key
        pred = params["w"] * states
        loss = jnp.mean((pred - target) ** 2)
        return loss, (batch_stats, jnp.array(0.0))
    return loss_fn

builder_mod.build_distance_train_loss = fake_build_loss

tx = optax.sgd(0.1)
init_state_1 = TrainStateExtended.create(
    apply_fn=None,
    params={"w": jnp.array(2.0, dtype=jnp.float32)},
    tx=tx,
)
init_state_2 = TrainStateExtended.create(
    apply_fn=None,
    params={"w": jnp.array(2.0, dtype=jnp.float32)},
    tx=tx,
)

states = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
targets = jnp.array([0.5, 1.5, 2.0, 2.5], dtype=jnp.float32)
sc = jnp.zeros((4,), dtype=jnp.int32)

train_1 = builder_mod.distance_train_builder(
    minibatch_size=4,
    model=object(),
    optimizer=tx,
    preproc_fn=lambda s, x: x,
    target_keys=("distance",),
    n_devices=1,
)
state_1, loss_1, _, _ = train_1(
    jax.random.PRNGKey(0),
    {"solve_config": sc, "state": states, "distance": targets},
    init_state_1,
)

train_2 = builder_mod.distance_train_builder(
    minibatch_size=2,
    model=object(),
    optimizer=tx,
    preproc_fn=lambda s, x: x,
    target_keys=("distance",),
    n_devices=2,
)
sharded_dataset = {
    "solve_config": sc.reshape((2, 2)),
    "state": states.reshape((2, 2)),
    "distance": targets.reshape((2, 2)),
}
state_2, loss_2, _, _ = train_2(jax.random.PRNGKey(0), sharded_dataset, init_state_2)

w1, w2 = float(state_1.params["w"]), float(state_2.params["w"])
assert abs(w1 - w2) < 1e-6, f"w mismatch: 1-dev={w1} vs 2-dev={w2}"
assert abs(float(loss_1) - float(loss_2)) < 1e-6, f"loss mismatch: {loss_1} vs {loss_2}"
"""
    repo_root = Path(__file__).resolve().parents[1]
    pythonpath = os.environ.get("PYTHONPATH")
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        "PYTHONPATH": (f"{repo_root}{os.pathsep}{pythonpath}" if pythonpath else str(repo_root)),
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# Author: tinker495.
# Under asymmetric valid target masks across shards (1 valid on device 0 vs. 4 valid on
# device 1), pmap training with a real Flax ResMLPModel (including BatchNorm batch_stats)
# must weight by global valid count to match single-device training over the exact same global
# minibatch, while keeping TrainLogInfo's leading device axis intact for total variance.
@pytest.mark.multi_device
def test_ec6_pmap_resmlp_batchnorm_asymmetric_mask_matches_single_device() -> None:
    import numpy as np
    import optax

    from neural_util.basemodel import ResMLPModel
    from neural_util.blueprint import ResMLPSpec
    from neural_util.heads import ScalarHead
    from train_util.distance_train_builder import distance_train_builder
    from train_util.train_state import TrainStateExtended

    assert jax.local_device_count() >= 2, (
        "Run multi_device tests with XLA_FLAGS=--xla_force_host_platform_device_count=4"
    )
    devices = jax.local_devices()[:2]
    model = ResMLPModel(
        cfg=ResMLPSpec(Res_N=1, initial_dim=16, hidden_dim=16, norm_fn="batch"),
        head=ScalarHead(),
        action_size=1,
    )
    # Identical 4-row feature matrix on both shards so BatchNorm computes identical batch
    # mean/var on 1-device (8 rows) and 2-device (4 + 4 rows), isolating masked-loss weighting.
    x_half = jax.random.normal(jax.random.PRNGKey(7), (4, 8), dtype=jnp.float32)
    x_full = jnp.concatenate([x_half, x_half], axis=0)
    sc_full = jnp.zeros((8,), dtype=jnp.int32)
    # Asymmetric valid target mask: 1 valid target on shard 0 vs. 4 valid targets on shard 1.
    targets_full = jnp.array(
        [10.0, jnp.inf, jnp.inf, jnp.inf, 1.0, 2.0, 3.0, 4.0], dtype=jnp.float32
    )

    variables = model.init(jax.random.PRNGKey(0), x_half)
    tx = optax.sgd(0.05)
    state_1 = TrainStateExtended.create(
        apply_fn=model.apply,
        params=variables["params"],
        batch_stats=variables["batch_stats"],
        tx=tx,
    )
    state_2 = TrainStateExtended.create(
        apply_fn=model.apply,
        params=variables["params"],
        batch_stats=variables["batch_stats"],
        tx=tx,
    )

    train_1 = distance_train_builder(
        minibatch_size=8,
        model=model,
        optimizer=tx,
        preproc_fn=lambda _sc, s: s,
        target_keys=("distance",),
        n_devices=1,
    )
    train_2 = distance_train_builder(
        minibatch_size=4,
        model=model,
        optimizer=tx,
        preproc_fn=lambda _sc, s: s,
        target_keys=("distance",),
        n_devices=2,
    )
    # Restrict pmap to first 2 host devices when running under device_count=4.
    del devices
    with jax.default_device(jax.devices("cpu")[0]):
        st1, loss1, _, _ = train_1(
            jax.random.PRNGKey(1),
            {"solve_config": sc_full, "state": x_full, "distance": targets_full},
            state_1,
        )
    sharded = {
        "solve_config": sc_full.reshape((2, 4)),
        "state": x_full.reshape((2, 4, 8)),
        "distance": targets_full.reshape((2, 4)),
    }
    st2, loss2, log_infos_2, diag_2 = train_2(jax.random.PRNGKey(1), sharded, state_2)

    assert float(loss2) == pytest.approx(float(loss1), abs=1e-4)
    for l1, l2 in zip(
        jax.tree_util.tree_leaves(st1.params),
        jax.tree_util.tree_leaves(st2.params),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(l2), np.asarray(l1), atol=1e-4)
    for b1, b2 in zip(
        jax.tree_util.tree_leaves(st1.batch_stats),
        jax.tree_util.tree_leaves(st2.batch_stats),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(b2), np.asarray(b1), atol=1e-4)
    assert int(diag_2["scalars"]["Diagnostics/health/nonfinite_count"]) == 0
    # log_infos must preserve the n_devices leading axis for TrainLogInfo total-variance reduction.
    pred_info = log_infos_2[0]
    assert pred_info._mean_value.shape == (2,)
    assert float(pred_info.variance) >= 0.0


# Author: tinker495.
# A loss-only NaN occurring strictly on a non-zero device (device 1) must propagate into
# diagnostics['scalars']['Diagnostics/health/nonfinite_count'] and the returned loss rather
# than being dropped when device 0 is sliced, and compile_with_example on pmap_train must
# compile AOT via .lower() without executing a training epoch.
@pytest.mark.multi_device
def test_ec6_pmap_non_device0_nan_diagnostic_and_compile_only_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    import optax

    import train_util.distance_train_builder as builder_mod
    from helpers.jax_compile import compile_with_example
    from train_util.train_state import TrainStateExtended

    assert jax.local_device_count() >= 2

    runtime_calls = 0

    def _on_runtime_step() -> None:
        nonlocal runtime_calls
        runtime_calls += 1

    def _fake_build_loss(_model, _preproc_fn, _loss_type, _loss_args, n_devices=1, **_kwargs):
        del n_devices, _kwargs

        def _loss_fn(params, batch_stats, solve_configs, states, target, key):
            del solve_configs, key
            jax.debug.callback(_on_runtime_step)
            # Zero gradient w.r.t. params, but emit NaN loss strictly when shard tag > 0 (device 1).
            base = jnp.sum(params["w"] * 0.0)
            shard_nan = jnp.where(jnp.any(target < 0.0), jnp.nan, jnp.float32(1.0))
            loss = base + jax.lax.stop_gradient(shard_nan)
            return loss, (batch_stats, jnp.array(0.0, dtype=jnp.float32))

        return _loss_fn

    monkeypatch.setattr(builder_mod, "build_distance_train_loss", _fake_build_loss)

    tx = optax.sgd(0.1)
    init_state = TrainStateExtended.create(
        apply_fn=None,
        params={"w": jnp.array([1.0, 2.0], dtype=jnp.float32)},
        tx=tx,
    )
    train_2 = builder_mod.distance_train_builder(
        minibatch_size=2,
        model=object(),
        optimizer=tx,
        preproc_fn=lambda _s, x: x,
        target_keys=("distance",),
        n_devices=2,
    )
    sharded = {
        "solve_config": jnp.zeros((2, 2), dtype=jnp.int32),
        "state": jnp.ones((2, 2), dtype=jnp.float32),
        # Device 0 has positive targets (finite loss); Device 1 has negative target (NaN loss).
        "distance": jnp.array([[1.0, 1.0], [-1.0, 1.0]], dtype=jnp.float32),
    }

    # compile_with_example must use .lower().compile() and execute 0 runtime steps.
    compile_with_example(train_2, jax.random.PRNGKey(0), sharded, init_state)
    jax.effects_barrier()
    assert runtime_calls == 0, "compile_with_example executed pmap_train instead of compiling AOT"

    state_2, loss_2, _, diag_2 = train_2(jax.random.PRNGKey(0), sharded, init_state)
    jax.block_until_ready((state_2, loss_2, diag_2))
    jax.effects_barrier()
    assert runtime_calls == 2
    assert not np.isfinite(float(loss_2))
    assert int(diag_2["scalars"]["Diagnostics/health/nonfinite_count"]) >= 1
