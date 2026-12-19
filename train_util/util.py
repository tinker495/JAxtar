from dataclasses import dataclass, field
import math
from typing import Any, Callable, Literal

import chex
import jax
import jax.numpy as jnp
import optax

BackupOperator = Literal["noisy_argmin", "sparsemax"]

# Domain salt separating backup-noise PRNG streams from inference keys without
# changing split cadence when noisy-argmin backup is disabled.
_BACKUP_NOISE_KEY_SALT = 0x5A17


def derive_backup_noise_key(
    base_key: chex.PRNGKey,
    chunk_idx: jax.Array | int | None = None,
) -> chex.PRNGKey:
    """Derive a statistically independent PRNG key for noisy-argmin backup."""
    root = jax.random.fold_in(base_key, _BACKUP_NOISE_KEY_SALT)
    return root if chunk_idx is None else jax.random.fold_in(root, chunk_idx)


def round_through_gradient(x: chex.Array) -> chex.Array:
    # x is a sigmoided value in the range [0, 1]. Use a straight-through estimator:
    # the forward pass returns jnp.round(x) while the gradient flows as if it were the identity.
    return x + jax.lax.stop_gradient(jnp.where(x > 0.5, 1.0, 0.0).astype(jnp.float32) - x)


def boltzmann_action_selection(
    q_values: chex.Array,
    temperature: float = 1.0 / 3.0,
    epsilon: float = 0.1,
) -> chex.Array:
    # Determine valid entries before sanitizing infinities
    mask = jnp.isfinite(q_values)
    q_values = jnp.nan_to_num(q_values, posinf=1e6, neginf=-1e6)

    # Scale Q-values by temperature for softmax
    safe_temperature = jnp.maximum(temperature, 1e-8)
    scaled_q_values = -q_values / safe_temperature

    # Apply mask before softmax to avoid overflow
    masked_q_values = jnp.where(mask, scaled_q_values, -jnp.inf)
    probs = jax.nn.softmax(masked_q_values, axis=1)
    probs = jnp.where(mask, probs, 0.0)

    # Row-wise normalization with guard
    row_sum = jnp.sum(probs, axis=1, keepdims=True)
    probs = jnp.where(row_sum > 0.0, probs / row_sum, probs)

    # Calculate uniform probabilities
    valid_actions = jnp.sum(mask, axis=1, keepdims=True)
    uniform_valid = jnp.where(mask, 1.0 / jnp.maximum(valid_actions, 1.0), 0.0)

    action_size = q_values.shape[1]
    uniform_all = jnp.ones_like(probs) / jnp.maximum(action_size, 1)

    # Fallback if no valid actions in a row
    probs = jnp.where(valid_actions > 0, probs, uniform_all)

    # ε-greedy mixing and final guard renormalization
    probs = probs * (1.0 - epsilon) + uniform_valid * epsilon
    probs = probs / (jnp.sum(probs, axis=1, keepdims=True) + 1e-8)
    return probs


def build_distance_train_loss(
    model: Any,
    preproc_fn: Callable,
    loss_type: str,
    loss_args: Any,
    n_devices: int = 1,
) -> Callable:
    """Build the per-minibatch train loss shared by distance-style trainers.

    The returned function has signature
    ``(params, batch_stats, solve_configs, states, *loss_inputs, key)`` and
    routes through ``model.train_loss`` with conditionally mutable batch_stats,
    returning ``(mean_loss, (new_batch_stats, log_infos))``.
    """

    def train_loss(
        params: Any,
        batch_stats: Any,
        solve_configs: chex.Array,
        states: chex.Array,
        *loss_inputs_and_key: Any,
    ):
        *loss_inputs, key = loss_inputs_and_key
        full_params = {"params": params}
        if batch_stats is not None:
            full_params["batch_stats"] = batch_stats

        target = loss_inputs[0]
        target_valid = jnp.isfinite(target)
        safe_target = jnp.where(target_valid, target, jnp.asarray(0.0, dtype=target.dtype))
        safe_loss_inputs = (safe_target, *loss_inputs[1:])

        preproc = jax.vmap(preproc_fn)(solve_configs, states)
        (per_sample_loss, log_infos), variable_updates = apply_with_conditional_batch_stats(
            model.apply,
            full_params,
            preproc,
            *safe_loss_inputs,
            training=True,
            n_devices=n_devices,
            method=model.train_loss,
            loss_type=loss_type,
            loss_args=loss_args,
            rngs={"params": key},
        )
        new_batch_stats = variable_updates.get("batch_stats", batch_stats)
        valid_mask = target_valid.reshape(per_sample_loss.shape)
        masked_loss = jnp.where(
            valid_mask, per_sample_loss, jnp.asarray(0.0, dtype=per_sample_loss.dtype)
        )
        valid_count = jnp.sum(valid_mask.astype(per_sample_loss.dtype))
        mean_loss = jnp.sum(masked_loss) / jnp.maximum(
            valid_count, jnp.asarray(1.0, dtype=per_sample_loss.dtype)
        )
        return mean_loss, (new_batch_stats, log_infos)

    return train_loss


def apply_with_conditional_batch_stats(
    apply_fn: Callable,
    params: Any,
    *apply_args,
    training: bool,
    n_devices: int = 1,
    collection: str = "batch_stats",
    axis_name: str = "devices",
    **apply_kwargs,
):
    """
    Call a Flax Module.apply while conditionally enabling mutable batch_stats during training.

    Returns (outputs, variable_updates_dict), where variable_updates_dict is empty when
    no mutable collection is used.
    """
    if training and collection in params:
        outputs, variable_updates = apply_fn(
            params, *apply_args, training=True, mutable=[collection], **apply_kwargs
        )
        if n_devices > 1:
            variable_updates = jax.lax.pmean(variable_updates, axis_name=axis_name)
        return outputs, variable_updates
    else:
        outputs = apply_fn(params, *apply_args, training=training, **apply_kwargs)
        return outputs, {}


def build_new_params_from_updates(
    params: Any, variable_updates: dict, collection: str = "batch_stats"
):
    new_params = {"params": params["params"]}
    if collection in variable_updates:
        new_params[collection] = variable_updates[collection]
    return new_params


def noisy_argmin_backup(
    selection_values: jax.Array,
    eval_values: jax.Array,
    *,
    noise_std: jax.Array | float,
    key: chex.PRNGKey,
    axis: int,
) -> jax.Array:
    """Select argmin under 1-sample Gaussian perturbation and evaluate unperturbed values.

    Non-finite entries in ``selection_values`` (invalid actions) stay ``+inf`` and finite
    perturbed scores are clamped to ``float32`` max so noise can never cause an overflow
    tie with an illegal action.
    """
    valid_mask = jnp.isfinite(selection_values)
    raw_std = jnp.asarray(noise_std, dtype=jnp.float32)
    safe_std = jnp.where(jnp.isfinite(raw_std), jnp.maximum(raw_std, 0.0), 0.0)
    noise = jax.random.normal(key, selection_values.shape, dtype=jnp.float32) * safe_std
    max_f32 = jnp.asarray(jnp.finfo(jnp.float32).max, dtype=jnp.float32)
    safe_selection = jnp.where(valid_mask, selection_values.astype(jnp.float32), 0.0)
    perturbed = jnp.where(valid_mask, jnp.minimum(safe_selection + noise, max_f32), jnp.inf)
    best_actions = jnp.argmin(perturbed, axis=axis, keepdims=True)
    return jnp.take_along_axis(eval_values, best_actions, axis=axis).squeeze(axis=axis)


def sparsemax_min_backup(
    selection_values: jax.Array,
    eval_values: jax.Array,
    *,
    temperature: jax.Array | float,
    axis: int,
) -> jax.Array:
    """Compute deterministic sparsemax-weighted min backup over valid actions.

    Projects ``-(selection_values - sel_min) / temperature`` onto the probability
    simplex via ``optax.projections.projection_simplex``. Because the best valid
    entry is shifted to ``0.0``, the simplex threshold is guaranteed ``>= -1.0``,
    so clamping invalid and far-suboptimal entries at ``-2.0`` is exact and keeps
    all inputs finite. Non-positive or non-finite temperatures fall back to exact
    hard argmin.
    """
    sel = jnp.moveaxis(selection_values, axis, -1)
    ev = jnp.moveaxis(eval_values, axis, -1)
    valid_mask = jnp.isfinite(sel)
    has_valid = jnp.any(valid_mask, axis=-1, keepdims=True)
    safe_sel_inf = jnp.where(valid_mask, sel.astype(jnp.float32), jnp.inf)
    hard_actions = jnp.argmin(safe_sel_inf, axis=-1, keepdims=True)
    hard_val = jnp.take_along_axis(ev, hard_actions, axis=-1).squeeze(-1)

    raw_tau = jnp.asarray(temperature, dtype=jnp.float32)
    use_sparse = jnp.isfinite(raw_tau) & (raw_tau > 0.0)
    safe_tau = jnp.where(use_sparse, raw_tau, 1.0)

    sel_min = jnp.where(has_valid, jnp.min(safe_sel_inf, axis=-1, keepdims=True), 0.0)
    safe_sel = jnp.where(valid_mask, sel.astype(jnp.float32), sel_min)
    # Exact floor: max(z) == 0 => simplex threshold >= -1, so any entry <= -2 has weight 0.
    z = jnp.where(valid_mask, jnp.maximum(-(safe_sel - sel_min) / safe_tau, -2.0), -2.0)

    flat_z = z.reshape((-1, z.shape[-1]))
    weights = jax.vmap(optax.projections.projection_simplex)(flat_z).reshape(z.shape)
    weights = jnp.where(valid_mask, weights, 0.0)
    safe_ev = jnp.where(valid_mask, ev.astype(jnp.float32), 0.0)
    sparse_val = jnp.sum(weights * safe_ev, axis=-1).astype(eval_values.dtype)
    sparse_val = jnp.where(has_valid.squeeze(-1), sparse_val, hard_val)
    return jnp.where(use_sparse, sparse_val, hard_val)


def masked_backup_shift_ms(target: jax.Array, hard_target: jax.Array) -> jax.Array:
    """Compute mean squared shift between perturbed and hard targets over finite entries."""
    finite_mask = jnp.isfinite(target) & jnp.isfinite(hard_target)
    safe_target = jnp.where(finite_mask, target.astype(jnp.float32), 0.0)
    safe_hard = jnp.where(finite_mask, hard_target.astype(jnp.float32), 0.0)
    denom = jnp.maximum(jnp.sum(finite_mask.astype(jnp.float32)), 1.0)
    return jnp.sum(jnp.square(safe_target - safe_hard)) / denom


@dataclass
class AdaptiveBackupNoiseTracker:
    """Track an EMA of debiased per-network noise std and scale it for noisy-argmin backup.

    Uses ``sigma_hat = sqrt(max((Var(y_noisy - pred) - E[(y_noisy - y_hard)^2]) / 2, 0))``.
    Subtracting ``E[(y_noisy - y_hard)^2]`` removes 1-sample target-jump variance so a
    converged zero-error network cannot sustain a non-zero feedback fixed point, centering
    via variance removes drift bias, and dividing by 2 accounts for the two independent
    state evaluations in ``y - pred``.
    """

    scale: float
    ema_decay: float = 0.9
    _ema_sigma: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale < 0.0:
            raise ValueError(f"scale must be finite and non-negative, got {self.scale!r}")
        if not math.isfinite(self.ema_decay) or not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be finite and in [0.0, 1.0), got {self.ema_decay!r}")

    @property
    def enabled(self) -> bool:
        return self.scale > 0.0

    @property
    def estimated_sigma(self) -> float:
        return 0.0 if self._ema_sigma is None else self._ema_sigma

    def current_std(self) -> float:
        if not self.enabled or self._ema_sigma is None:
            return 0.0
        return self.scale * self._ema_sigma

    def update(self, td_error_var: float, backup_shift_ms: float = 0.0) -> None:
        if not self.enabled:
            return
        # Ignore transient non-finite/negative batch diagnostics so a single unstable step
        # cannot poison the running noise estimate.
        if (
            not math.isfinite(td_error_var)
            or td_error_var < 0.0
            or not math.isfinite(backup_shift_ms)
            or backup_shift_ms < 0.0
        ):
            return
        sigma_hat = math.sqrt(max((float(td_error_var) - float(backup_shift_ms)) * 0.5, 0.0))
        if self._ema_sigma is None:
            self._ema_sigma = sigma_hat
        else:
            self._ema_sigma = self.ema_decay * self._ema_sigma + (1.0 - self.ema_decay) * sigma_hat
