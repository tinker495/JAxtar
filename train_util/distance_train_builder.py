"""Shared distance-style neural trainer."""

from __future__ import annotations

import math
from typing import Any, Callable

import chex
import jax
import jax.numpy as jnp
import optax

from neural_util.basemodel import DistanceModel
from train_util.optimizer import get_eval_params, get_skipped_nonfinite_steps
from train_util.sampling import minibatch_datasets
from train_util.train_logs import TARGET_GAP_BEFORE_TAG
from train_util.train_state import TrainStateExtended
from train_util.util import build_distance_train_loss

_METRIC_EPSILON = 1e-12


def _tree_rms(tree) -> chex.Array:
    element_count = max(optax.tree.size(tree), 1)
    return optax.tree.norm(optax.tree.cast(tree, jnp.float32)) / math.sqrt(element_count)


def _tree_leaf_rms(tree) -> chex.Array:
    return jnp.stack(
        [
            jnp.sqrt(jnp.mean(jnp.square(jnp.asarray(leaf, dtype=jnp.float32))))
            for leaf in jax.tree_util.tree_leaves(tree)
        ]
    )


def _tree_nonfinite_count(tree) -> chex.Array:
    return sum(
        (jnp.sum(~jnp.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(tree)),
        start=jnp.array(0, dtype=jnp.int32),
    )


def _relative_tree_gap(tree, reference_tree) -> chex.Array:
    return _tree_rms(optax.tree.sub(tree, reference_tree)) / (_tree_rms(tree) + _METRIC_EPSILON)


def target_online_gap(state: TrainStateExtended) -> chex.Array:
    eval_params = get_eval_params(state.opt_state, state.params)
    return _relative_tree_gap(eval_params, state.target_params)


def distance_train_builder(
    *,
    minibatch_size: int,
    model: DistanceModel,
    optimizer: optax.GradientTransformation,
    preproc_fn: Callable,
    target_keys: tuple[str, ...],
    n_devices: int = 1,
    loss_type: str = "mse",
    loss_args: dict[str, Any] | None = None,
    replay_ratio: int = 1,
    consistency_loss_weight: float = 0.0,
):
    """Build a train step. Single-device calls consume the supplied training state."""
    if not math.isfinite(consistency_loss_weight) or consistency_loss_weight < 0.0:
        raise ValueError(
            "consistency_loss_weight must be finite and non-negative, got "
            f"{consistency_loss_weight!r}."
        )
    use_consistency = consistency_loss_weight > 0.0
    if use_consistency and minibatch_size % 2 != 0:
        raise ValueError(
            f"consistency_loss_weight > 0 requires an even minibatch_size, got {minibatch_size}."
        )
    has_valid_action_mask = use_consistency and ("action" in target_keys)
    effective_target_keys = target_keys
    if use_consistency:
        effective_target_keys = target_keys + ("edge_cost", "edge_is_prev")
        if has_valid_action_mask:
            effective_target_keys = effective_target_keys + ("valid_action_mask",)

    train_loss = build_distance_train_loss(
        model,
        preproc_fn,
        loss_type,
        loss_args,
        n_devices=n_devices,
        consistency_loss_weight=float(consistency_loss_weight),
        num_base_targets=len(target_keys),
        has_valid_action_mask=has_valid_action_mask,
    )

    def train(key: chex.PRNGKey, dataset: dict[str, chex.Array], state: TrainStateExtended):
        solve_configs = dataset["solve_config"]
        states = dataset["state"]
        targets = tuple(dataset[name] for name in effective_target_keys)
        data_size = targets[0].shape[0]
        batch_size = math.ceil(data_size / minibatch_size)

        def train_loop(carry, batched_dataset):
            state, key = carry
            step_key, key = jax.random.split(key)
            solve_configs_b, states_b, *target_batches = batched_dataset

            (loss, (new_batch_stats, log_infos)), grads = jax.value_and_grad(
                train_loss, has_aux=True
            )(
                state.params,
                state.batch_stats,
                solve_configs_b,
                states_b,
                *target_batches,
                step_key,
            )

            if n_devices > 1:
                grads = jax.lax.psum(grads, axis_name="devices")

            aggregate_grad_norm = optax.tree.norm(grads)
            normalized_grads = jax.tree_util.tree_map(lambda grad: grad / n_devices, grads)
            normalized_grad_norm = optax.tree.norm(normalized_grads)
            parameter_rms_before = _tree_rms(state.params)
            parameter_leaf_rms_before = _tree_leaf_rms(state.params)
            updates, opt_state = optimizer.update(grads, state.opt_state, params=state.params)
            params = optax.apply_updates(state.params, updates)
            update_rms = _tree_rms(updates)
            update_leaf_rms = _tree_leaf_rms(updates)
            metrics = {
                "aggregate_grad_norm": aggregate_grad_norm,
                "normalized_grad_norm": normalized_grad_norm,
                "grad_leaf_rms": _tree_leaf_rms(normalized_grads),
                "update_rms": update_rms,
                "update_leaf_rms": update_leaf_rms,
                "relative_update": update_rms / (parameter_rms_before + _METRIC_EPSILON),
                "relative_update_leaf": update_leaf_rms
                / (parameter_leaf_rms_before + _METRIC_EPSILON),
                "nonfinite_count": (
                    _tree_nonfinite_count(grads)
                    + _tree_nonfinite_count(updates)
                    + _tree_nonfinite_count(params)
                    + (~jnp.isfinite(loss)).astype(jnp.int32)
                ),
            }
            new_state = state.replace(
                params=params,
                batch_stats=new_batch_stats,
                opt_state=opt_state,
                step=state.step + 1,
            )

            return (new_state, key), (loss, log_infos, metrics)

        def replay_loop(state, replay_key):
            key_replay, key_train = jax.random.split(replay_key)
            batched = minibatch_datasets(
                solve_configs,
                states,
                *targets,
                data_size=data_size,
                batch_size=batch_size,
                minibatch_size=minibatch_size,
                key=key_replay,
                paired_edges=use_consistency,
            )

            (state, _), (losses, log_infos, metrics) = jax.lax.scan(
                train_loop,
                (state, key_train),
                batched,
            )
            return state, (losses, log_infos, metrics)

        replay_keys = jax.random.split(key, replay_ratio)
        new_state, (losses, log_infos, metrics) = jax.lax.scan(replay_loop, state, replay_keys)
        diagnostics = {
            "scalars": {
                "Diagnostics/param/rms": _tree_rms(new_state.params),
                "Diagnostics/grad/norm_mean": jnp.mean(metrics["normalized_grad_norm"]),
                "Diagnostics/grad/norm_max": jnp.max(metrics["normalized_grad_norm"]),
                "Diagnostics/grad/agg_norm_mean": jnp.mean(metrics["aggregate_grad_norm"]),
                "Diagnostics/grad/agg_norm_max": jnp.max(metrics["aggregate_grad_norm"]),
                "Diagnostics/update/rms": jnp.mean(metrics["update_rms"]),
                "Diagnostics/update/to_param_ratio": jnp.mean(metrics["relative_update"]),
                "Diagnostics/health/nonfinite_count": jnp.max(metrics["nonfinite_count"]),
                "Diagnostics/health/skipped_steps": get_skipped_nonfinite_steps(
                    new_state.opt_state
                ),
                TARGET_GAP_BEFORE_TAG: target_online_gap(new_state),
            },
            "histograms": {
                "Diagnostics/param/layer_rms": _tree_leaf_rms(new_state.params),
                "Diagnostics/grad/layer_rms": metrics["grad_leaf_rms"].reshape(-1),
                "Diagnostics/update/layer_rms": metrics["update_leaf_rms"].reshape(-1),
                "Diagnostics/update/layer_to_param_ratio": metrics["relative_update_leaf"].reshape(
                    -1
                ),
            },
        }
        return new_state, jnp.mean(losses), log_infos, diagnostics

    if n_devices > 1:

        def pmap_train(key, dataset, state):
            keys = jax.random.split(key, n_devices)
            new_state, loss, log_infos, diagnostics = jax.pmap(
                train, in_axes=(0, 0, None), axis_name="devices"
            )(keys, dataset, state)
            return (
                jax.tree_util.tree_map(lambda xs: xs[0], new_state),
                jnp.mean(loss),
                log_infos,
                jax.tree_util.tree_map(lambda xs: xs[0], diagnostics),
            )

        return pmap_train

    return jax.jit(train, donate_argnums=(2,))
