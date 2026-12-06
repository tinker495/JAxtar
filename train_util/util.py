from typing import Any, Callable

import chex
import jax
import jax.numpy as jnp

from train_util.train_logs import TrainLogInfo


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


def forward_consistency_loss(
    values: jax.Array,
    edge_cost: jax.Array,
    edge_is_prev: jax.Array,
    *,
    valid_action_mask: jax.Array | None = None,
) -> jax.Array:
    """Squared forward consistency violation max(0, V(child) - V(parent) - c)^2 on paired rows.

    Expects even rows ``0::2`` to hold parent candidates and odd rows ``1::2`` to hold child
    candidates. Flows two-sided gradients so depressed parents are pulled upward while
    overestimated children are pulled downward.
    """
    vals = jnp.asarray(values)
    if valid_action_mask is None:
        v_pred = jnp.squeeze(vals, axis=-1)
        row_valid = jnp.ones_like(v_pred, dtype=jnp.bool_)
    else:
        mask = jnp.asarray(valid_action_mask, dtype=jnp.bool_)
        row_valid = jnp.any(mask, axis=-1)
        # Double-where keeps min finite on dead-end rows so reverse-mode gradients never NaN.
        safe_mask = jnp.where(row_valid[:, jnp.newaxis], mask, True)
        masked_q = jnp.where(safe_mask, vals, jnp.inf)
        v_pred = jnp.where(row_valid, jnp.min(masked_q, axis=-1), 0.0)

    v_parent = v_pred[0::2]
    v_child = v_pred[1::2]
    cost = jnp.asarray(edge_cost, dtype=v_pred.dtype)[1::2]
    prev_mask = jnp.asarray(edge_is_prev, dtype=jnp.bool_)[1::2]
    valid = prev_mask & row_valid[0::2] & row_valid[1::2] & jnp.isfinite(cost) & (cost >= 0.0)
    safe_cost = jnp.where(valid, cost, 0.0)
    violation = jnp.maximum(0.0, v_child - v_parent - safe_cost)
    sq_violation = jnp.where(valid, jnp.square(violation), 0.0)
    denom = jnp.maximum(jnp.sum(valid.astype(v_pred.dtype)), 1.0)
    return jnp.sum(sq_violation) / denom


def build_distance_train_loss(
    model: Any,
    preproc_fn: Callable,
    loss_type: str,
    loss_args: Any,
    n_devices: int = 1,
    consistency_loss_weight: float = 0.0,
    num_base_targets: int = 1,
    has_valid_action_mask: bool = False,
) -> Callable:
    """Build the per-minibatch train loss shared by distance-style trainers.

    The returned function has signature
    ``(params, batch_stats, solve_configs, states, *loss_inputs, key)`` and
    routes through ``model.train_loss`` with conditionally mutable batch_stats,
    returning ``(mean_loss, (new_batch_stats, log_infos))``.
    """
    use_consistency = consistency_loss_weight > 0.0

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
        if not use_consistency:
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

        base_inputs = loss_inputs[:num_base_targets]
        edge_cost = loss_inputs[num_base_targets]
        edge_is_prev = loss_inputs[num_base_targets + 1]
        valid_action_mask = loss_inputs[num_base_targets + 2] if has_valid_action_mask else None
        (per_sample_loss, log_infos, decoded_values), variable_updates = (
            apply_with_conditional_batch_stats(
                model.apply,
                full_params,
                preproc,
                *base_inputs,
                training=True,
                n_devices=n_devices,
                method=model.train_loss_and_values,
                loss_type=loss_type,
                loss_args=loss_args,
                rngs={"params": key},
            )
        )
        cons_loss = forward_consistency_loss(
            decoded_values,
            edge_cost,
            edge_is_prev,
            valid_action_mask=valid_action_mask,
        )
        total_loss = jnp.mean(per_sample_loss) + consistency_loss_weight * cons_loss
        log_infos = (*log_infos, TrainLogInfo("Losses/consistency", cons_loss, log_histogram=False))
        new_batch_stats = variable_updates.get("batch_stats", batch_stats)
        return total_loss, (new_batch_stats, log_infos)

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
