"""
TrainStateExtended: Extends Flax TrainState to manage batch_stats and target_params.

Encapsulates training state into a single object following the standard JAX/Flax pattern.
"""

from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax.training import train_state

from train_util.optimizer import get_eval_params, init_optimizer_state


class TrainStateExtended(train_state.TrainState):
    """
    Extended Flax TrainState class.

    Attributes:
        batch_stats: Non-trainable statistics used in BatchNormalization, etc.
        target_params: Target network parameters (used in DAVI, DQN, etc.).
        target_batch_stats: Frozen target-network BatchNorm statistics.
    """

    batch_stats: Any = None
    target_params: Any = None
    target_batch_stats: Any = None

    @classmethod
    def create(
        cls,
        *,
        apply_fn,
        params,
        tx: optax.GradientTransformation,
        opt_state: optax.OptState | None = None,
        batch_stats=None,
        target_params=None,
        target_batch_stats=None,
        **kwargs,
    ):
        """
        Create a state with its own model buffers for single-device donation.

        Args:
            apply_fn: The model's apply function.
            params: Trainable parameters (e.g., {'params': ...}).
            tx: Optax optimizer.
            opt_state: Independently initialized optimizer state, if already available.
            batch_stats: BatchNorm statistics (optional).
            target_params: Target network parameters (optional, defaults to a copy of params).
            target_batch_stats: Target BatchNorm statistics (defaults to batch_stats).

        Returns:
            A TrainStateExtended instance.
        """
        return cls(
            step=jnp.zeros((), dtype=jnp.int32),
            apply_fn=apply_fn,
            params=jax.tree.map(jnp.copy, params),
            tx=tx,
            opt_state=(init_optimizer_state(tx, params) if opt_state is None else opt_state),
            batch_stats=jax.tree.map(jnp.copy, batch_stats),
            target_params=jax.tree.map(
                jnp.copy, params if target_params is None else target_params
            ),
            target_batch_stats=jax.tree.map(
                jnp.copy,
                batch_stats if target_batch_stats is None else target_batch_stats,
            ),
            **kwargs,
        )

    def get_full_params(self) -> dict:
        """
        Returns a dictionary combining params and batch_stats for saving.

        Returns:
            Dictionary in the form {'params': ..., 'batch_stats': ...}.
        """
        full_params = {"params": self.params}
        if self.batch_stats is not None:
            full_params["batch_stats"] = self.batch_stats
        return full_params

    def get_full_eval_params(self) -> dict:
        """
        Returns a dictionary combining eval params and batch_stats for saving/evaluating.
        For schedule-free optimizers, this returns the evaluation parameters.
        For standard optimizers, this returns the same as get_full_params.

        Returns:
            Dictionary in the form {'params': ..., 'batch_stats': ...}.
        """
        eval_params = get_eval_params(self.opt_state, self.params)
        full_params = {"params": eval_params}
        if self.batch_stats is not None:
            full_params["batch_stats"] = self.batch_stats
        return full_params

    def apply_gradients(self, *, grads, **kwargs):
        """
        Returns the new state after applying gradients.

        Calls base TrainState.apply_gradients and maintains batch_stats and target_params.
        """
        new_state = super().apply_gradients(grads=grads, **kwargs)
        return new_state.replace(
            batch_stats=self.batch_stats,
            target_params=self.target_params,
            target_batch_stats=self.target_batch_stats,
        )

    def update_batch_stats(self, batch_stats):
        """Updates batch_stats."""
        return self.replace(batch_stats=jax.tree.map(jnp.copy, batch_stats))

    def update_target_params(self, target_params):
        """Updates target_params."""
        return self.replace(target_params=jax.tree.map(jnp.copy, target_params))


def _target_snapshot(
    target: tuple[Any, Any], online: tuple[Any, Any], tau: float | None
) -> tuple[Any, Any]:
    params, stats = online
    if tau is None:
        params = jax.tree.map(jnp.copy, params)
    else:
        params = optax.incremental_update(params, target[0], tau)
    return params, jax.tree.map(jnp.copy, stats)


# A hard update needs the old targets as output buffers even though it ignores their values.
_reuse_target_buffers = jax.jit(_target_snapshot, donate_argnums=(0,), keep_unused=True)


def _update_target(
    state: TrainStateExtended, tau: float | None, donate: bool
) -> TrainStateExtended:
    snapshot = _reuse_target_buffers if donate else _target_snapshot
    params, stats = snapshot(
        (state.target_params, state.target_batch_stats),
        (get_eval_params(state.opt_state, state.params), state.batch_stats),
        tau,
    )
    return state.replace(target_params=params, target_batch_stats=stats)


def soft_update_target(
    state: TrainStateExtended, tau: float, *, donate: bool = False
) -> TrainStateExtended:
    """Polyak-average parameters and refresh BatchNorm stats, optionally consuming old targets."""
    return _update_target(state, tau, donate)


def hard_update_target(state: TrainStateExtended, *, donate: bool = False) -> TrainStateExtended:
    """Snapshot evaluation parameters and BatchNorm stats, optionally consuming old targets."""
    return _update_target(state, None, donate)
