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
