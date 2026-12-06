from typing import Any, Callable

import chex
import jax
import jax.numpy as jnp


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


def boltzmann_min_backup(
    values: chex.Array,
    valid_mask: chex.Array,
    temperature: jax.typing.ArrayLike,
    *,
    axis: int = -1,
    selection_values: chex.Array | None = None,
) -> chex.Array:
    """Compute hard min (temperature == 0) or Boltzmann-min backup over valid actions.

    When ``selection_values`` is provided, action weights (or argmin when temperature == 0)
    are derived from ``selection_values`` while aggregating ``values`` (Double Expected SARSA).
    """
    valid = jnp.asarray(valid_mask, dtype=jnp.bool_)
    masked_values = jnp.where(valid, values, jnp.inf)
    if selection_values is None:
        hard_result = jnp.min(masked_values, axis=axis)
        sel = values
    else:
        masked_sel = jnp.where(valid, selection_values, jnp.inf)
        best_idx = jnp.argmin(masked_sel, axis=axis, keepdims=True)
        hard_result = jnp.squeeze(
            jnp.take_along_axis(masked_values, best_idx, axis=axis), axis=axis
        )
        sel = selection_values

    has_valid = jnp.any(valid, axis=axis, keepdims=True)
    masked_sel_for_min = jnp.where(valid, sel, jnp.inf)
    sel_min = jnp.where(has_valid, jnp.min(masked_sel_for_min, axis=axis, keepdims=True), 0.0)
    temp_arr = jnp.asarray(temperature, dtype=values.dtype)
    safe_temp = jnp.maximum(temp_arr, jnp.asarray(1e-8, dtype=values.dtype))
    safe_sel_diff = jnp.where(valid, sel - sel_min, 0.0)
    logits = jnp.where(valid, -safe_sel_diff / safe_temp, -jnp.inf)
    # Guard all-invalid rows so softmax never evaluates 0/0.
    safe_logits = jnp.where(has_valid, logits, 0.0)
    weights = jnp.where(valid, jax.nn.softmax(safe_logits, axis=axis), 0.0)
    safe_values = jnp.where(valid, values, 0.0)
    soft_sum = jnp.sum(weights * safe_values, axis=axis)
    soft_result = jnp.where(jnp.squeeze(has_valid, axis=axis), soft_sum, jnp.inf)
    return jnp.where(temp_arr > 0.0, soft_result, hard_result)


def resolve_backup_temperature(
    *,
    step: int,
    total_steps: int,
    start_temperature: float,
    end_temperature: float | None,
    warmup_steps: int = 0,
) -> float:
    """Resolve static Boltzmann or linearly annealed DBS temperature for the TD phase."""
    if end_temperature is None:
        return float(start_temperature)
    td_steps = max(1, total_steps - warmup_steps)
    if td_steps <= 1:
        return float(start_temperature)
    progress = min(1.0, max(0.0, (step - warmup_steps) / (td_steps - 1)))
    return float(start_temperature + (end_temperature - start_temperature) * progress)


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

        preproc = jax.vmap(preproc_fn)(solve_configs, states)
        (per_sample_loss, log_infos), variable_updates = apply_with_conditional_batch_stats(
            model.apply,
            full_params,
            preproc,
            *loss_inputs,
            training=True,
            n_devices=n_devices,
            method=model.train_loss,
            loss_type=loss_type,
            loss_args=loss_args,
            rngs={"params": key},
        )
        new_batch_stats = variable_updates.get("batch_stats", batch_stats)
        return jnp.mean(per_sample_loss), (new_batch_stats, log_infos)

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
