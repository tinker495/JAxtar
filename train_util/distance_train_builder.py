"""Shared distance-style neural trainer."""

from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple

import chex
import jax
import jax.numpy as jnp
import optax

from train_util.optimizer import get_eval_params, get_skipped_nonfinite_steps
from train_util.sampling import minibatch_datasets
from train_util.train_logs import (
    LOSS_DIFF_LOG_NAME,
    PRED_LOG_NAME,
    TARGET_GAP_BEFORE_TAG,
    TrainLogInfo,
)
from train_util.train_state import TrainStateExtended
from train_util.util import build_distance_train_loss

_METRIC_EPSILON = 1e-12


class _DiagAccum(NamedTuple):
    loss_sum: chex.Array
    grad_norm_sum: chex.Array
    grad_norm_max: chex.Array
    update_rms_sum: chex.Array
    relative_update_sum: chex.Array
    grad_leaf_rms_sum: chex.Array
    update_leaf_rms_sum: chex.Array
    relative_update_leaf_sum: chex.Array
    max_nonfinite_count: chex.Array
    param_rms: chex.Array
    param_leaf_rms: chex.Array
    step_count: chex.Array


class _MeanAccum(NamedTuple):
    total: chex.Array


class _MomentAccum(NamedTuple):
    mean: chex.Array
    m2: chex.Array
    sample: chex.Array


_LOG_ACCUM_LEAF_TYPES = (_MeanAccum, _MomentAccum, TrainLogInfo)


def _is_log_accum_leaf(value: Any) -> bool:
    return isinstance(value, _LOG_ACCUM_LEAF_TYPES)


def _needs_sample_and_moments(info: TrainLogInfo) -> bool:
    return info.log_histogram or info.name in (PRED_LOG_NAME, LOSS_DIFF_LOG_NAME)


def _init_log_leaf(leaf: Any) -> Any:
    if isinstance(leaf, TrainLogInfo):
        zero = jnp.zeros((), dtype=jnp.float32)
        if _needs_sample_and_moments(leaf):
            return _MomentAccum(
                mean=zero,
                m2=zero,
                sample=jnp.zeros(leaf.data.shape, dtype=leaf.data.dtype),
            )
        return _MeanAccum(total=zero)
    return jnp.zeros(leaf.shape, dtype=leaf.dtype)


def _update_log_leaf(acc_leaf: Any, step_leaf: Any, new_count: chex.Array) -> Any:
    if isinstance(acc_leaf, _MomentAccum):
        data_f32 = jnp.asarray(step_leaf.data, dtype=jnp.float32)
        batch_mean = jnp.mean(data_f32)
        batch_var = (
            jnp.zeros((), dtype=jnp.float32)
            if data_f32.size <= 1
            else jnp.mean(jnp.square(data_f32 - batch_mean))
        )
        # Chan/Welford parallel variance avoids float32 cancellation on high-offset predictions.
        delta = batch_mean - acc_leaf.mean
        new_mean = acc_leaf.mean + delta / new_count
        new_m2 = acc_leaf.m2 + batch_var + delta * (batch_mean - new_mean)
        return _MomentAccum(
            mean=new_mean,
            m2=new_m2,
            sample=jnp.asarray(step_leaf.data, dtype=acc_leaf.sample.dtype),
        )
    if isinstance(acc_leaf, _MeanAccum):
        batch_mean = jnp.mean(jnp.asarray(step_leaf.data, dtype=jnp.float32))
        return _MeanAccum(total=acc_leaf.total + batch_mean)
    return jnp.asarray(step_leaf, dtype=acc_leaf.dtype)


def _finalize_log_leaf(acc_leaf: Any, struct_leaf: Any, total_steps: int) -> Any:
    if isinstance(acc_leaf, _MomentAccum):
        return TrainLogInfo(
            struct_leaf.name,
            acc_leaf.sample,
            log_mean=struct_leaf.log_mean,
            log_histogram=struct_leaf.log_histogram,
            mean_value=acc_leaf.mean,
            var_value=acc_leaf.m2 / total_steps,
        )
    if isinstance(acc_leaf, _MeanAccum):
        mean_value = acc_leaf.total / total_steps
        return TrainLogInfo(
            struct_leaf.name,
            mean_value,
            log_mean=struct_leaf.log_mean,
            log_histogram=struct_leaf.log_histogram,
            mean_value=mean_value,
        )
    return acc_leaf


def _tree_leaf_sq_sums(tree: Any) -> tuple[chex.Array, chex.Array, int]:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        empty = jnp.zeros((0,), dtype=jnp.float32)
        return empty, empty, 1
    sq_sums = jnp.stack(
        [jnp.sum(jnp.square(jnp.asarray(leaf, dtype=jnp.float32))) for leaf in leaves]
    )
    leaf_sizes = jnp.asarray([max(int(jnp.size(leaf)), 1) for leaf in leaves], dtype=jnp.float32)
    total_size = max(sum(int(jnp.size(leaf)) for leaf in leaves), 1)
    return sq_sums, leaf_sizes, total_size


def _sq_sums_to_stats(
    sq_sums: chex.Array, leaf_sizes: chex.Array, total_size: int
) -> tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
    sq_total = jnp.sum(sq_sums)
    norm = jnp.sqrt(sq_total)
    rms = norm / math.sqrt(total_size)
    leaf_rms = jnp.sqrt(sq_sums / leaf_sizes)
    return sq_total, norm, rms, leaf_rms


def _tree_rms(tree: Any) -> chex.Array:
    sq_sums, _, total_size = _tree_leaf_sq_sums(tree)
    return jnp.sqrt(jnp.sum(sq_sums)) / math.sqrt(total_size)


def _tree_nonfinite_count(tree: Any) -> chex.Array:
    return sum(
        (jnp.sum(~jnp.isfinite(leaf), dtype=jnp.int32) for leaf in jax.tree_util.tree_leaves(tree)),
        start=jnp.array(0, dtype=jnp.int32),
    )


def _relative_tree_gap(tree: Any, reference_tree: Any) -> chex.Array:
    return _tree_rms(optax.tree.sub(tree, reference_tree)) / (_tree_rms(tree) + _METRIC_EPSILON)


def target_online_gap(state: TrainStateExtended) -> chex.Array:
    eval_params = get_eval_params(state.opt_state, state.params)
    return _relative_tree_gap(eval_params, state.target_params)


def distance_train_builder(
    *,
    minibatch_size: int,
    model: Any,
    optimizer: optax.GradientTransformation,
    preproc_fn: Callable,
    target_keys: tuple[str, ...],
    n_devices: int = 1,
    loss_type: str = "mse",
    loss_args: dict[str, Any] | None = None,
    replay_ratio: int = 1,
):
    """Build a train step. Single-device calls consume the supplied training state."""
    train_loss = build_distance_train_loss(
        model, preproc_fn, loss_type, loss_args, n_devices=n_devices
    )

    def train(key: chex.PRNGKey, dataset: dict[str, chex.Array], state: TrainStateExtended):
        solve_configs = dataset["solve_config"]
        states = dataset["state"]
        targets = tuple(dataset[name] for name in target_keys)
        data_size = targets[0].shape[0]
        batch_size = math.ceil(data_size / minibatch_size)
        total_steps = replay_ratio * batch_size

        def _minibatch_shape(tree: Any) -> Any:
            return jax.tree.map(
                lambda leaf: jax.ShapeDtypeStruct((minibatch_size, *leaf.shape[1:]), leaf.dtype),
                tree,
            )

        _, (_, log_info_struct) = jax.eval_shape(
            train_loss,
            state.params,
            state.batch_stats,
            _minibatch_shape(solve_configs),
            _minibatch_shape(states),
            *(_minibatch_shape(target) for target in targets),
            key,
        )

        init_param_sq_sums, init_param_leaf_sizes, init_param_total_size = _tree_leaf_sq_sums(
            state.params
        )
        _, _, init_param_rms, init_param_leaf_rms = _sq_sums_to_stats(
            init_param_sq_sums, init_param_leaf_sizes, init_param_total_size
        )
        zero_f32 = jnp.zeros((), dtype=jnp.float32)
        zero_leaves = jnp.zeros_like(init_param_leaf_rms)
        init_diag = _DiagAccum(
            loss_sum=zero_f32,
            grad_norm_sum=zero_f32,
            grad_norm_max=zero_f32,
            update_rms_sum=zero_f32,
            relative_update_sum=zero_f32,
            grad_leaf_rms_sum=zero_leaves,
            update_leaf_rms_sum=zero_leaves,
            relative_update_leaf_sum=zero_leaves,
            max_nonfinite_count=jnp.zeros((), dtype=jnp.int32),
            param_rms=init_param_rms,
            param_leaf_rms=init_param_leaf_rms,
            step_count=zero_f32,
        )
        init_log_accum = jax.tree_util.tree_map(
            _init_log_leaf, log_info_struct, is_leaf=_is_log_accum_leaf
        )

        def train_loop(carry, batched_dataset):
            state, key, diag, log_accum = carry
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

            loss_nonfinite = (~jnp.isfinite(loss)).astype(jnp.int32)
            if n_devices > 1:
                grads = jax.lax.pmean(grads, axis_name="devices")
                loss = jax.lax.pmean(loss, axis_name="devices")
                loss_nonfinite = jax.lax.psum(loss_nonfinite, axis_name="devices")

            grad_sq_sums, grad_leaf_sizes, grad_total_size = _tree_leaf_sq_sums(grads)
            grad_sq_total, grad_norm, _, grad_leaf_rms = _sq_sums_to_stats(
                grad_sq_sums, grad_leaf_sizes, grad_total_size
            )

            updates, opt_state = optimizer.update(grads, state.opt_state, params=state.params)
            params = optax.apply_updates(state.params, updates)

            update_sq_sums, update_leaf_sizes, update_total_size = _tree_leaf_sq_sums(updates)
            update_sq_total, _, update_rms, update_leaf_rms = _sq_sums_to_stats(
                update_sq_sums, update_leaf_sizes, update_total_size
            )

            param_sq_sums, param_leaf_sizes, param_total_size = _tree_leaf_sq_sums(params)
            param_sq_total, _, param_rms_after, param_leaf_rms_after = _sq_sums_to_stats(
                param_sq_sums, param_leaf_sizes, param_total_size
            )

            # Squares are non-negative, so a finite sum rules out every NaN/Inf without extra scans;
            # overflow on huge finite values falls back to the exact elementwise count safely.
            all_finite = (
                jnp.isfinite(grad_sq_total)
                & jnp.isfinite(update_sq_total)
                & jnp.isfinite(param_sq_total)
            )
            tree_nonfinite = jax.lax.cond(
                all_finite,
                lambda: jnp.int32(0),
                lambda: (
                    _tree_nonfinite_count(grads)
                    + _tree_nonfinite_count(updates)
                    + _tree_nonfinite_count(params)
                ),
            )
            nonfinite_count = tree_nonfinite + loss_nonfinite
            if n_devices > 1:
                nonfinite_count = jax.lax.pmax(nonfinite_count, axis_name="devices")

            relative_update = update_rms / (diag.param_rms + _METRIC_EPSILON)
            relative_update_leaf = update_leaf_rms / (diag.param_leaf_rms + _METRIC_EPSILON)
            new_count = diag.step_count + jnp.float32(1.0)

            new_diag = _DiagAccum(
                loss_sum=diag.loss_sum + jnp.asarray(loss, dtype=jnp.float32),
                grad_norm_sum=diag.grad_norm_sum + grad_norm,
                grad_norm_max=jnp.maximum(diag.grad_norm_max, grad_norm),
                update_rms_sum=diag.update_rms_sum + update_rms,
                relative_update_sum=diag.relative_update_sum + relative_update,
                grad_leaf_rms_sum=diag.grad_leaf_rms_sum + grad_leaf_rms,
                update_leaf_rms_sum=diag.update_leaf_rms_sum + update_leaf_rms,
                relative_update_leaf_sum=diag.relative_update_leaf_sum + relative_update_leaf,
                max_nonfinite_count=jnp.maximum(diag.max_nonfinite_count, nonfinite_count),
                param_rms=param_rms_after,
                param_leaf_rms=param_leaf_rms_after,
                step_count=new_count,
            )
            new_log_accum = jax.tree_util.tree_map(
                lambda acc, step: _update_log_leaf(acc, step, new_count),
                log_accum,
                log_infos,
                is_leaf=_is_log_accum_leaf,
            )
            new_state = state.replace(
                params=params,
                batch_stats=new_batch_stats,
                opt_state=opt_state,
                step=state.step + 1,
            )

            return (new_state, key, new_diag, new_log_accum), None

        def replay_loop(carry, replay_key):
            state, diag, log_accum = carry
            key_replay, key_train = jax.random.split(replay_key)
            batched = minibatch_datasets(
                solve_configs,
                states,
                *targets,
                data_size=data_size,
                batch_size=batch_size,
                minibatch_size=minibatch_size,
                key=key_replay,
            )

            (state, _, diag, log_accum), _ = jax.lax.scan(
                train_loop,
                (state, key_train, diag, log_accum),
                batched,
            )
            return (state, diag, log_accum), None

        replay_keys = jax.random.split(key, replay_ratio)
        (new_state, final_diag, final_log_accum), _ = jax.lax.scan(
            replay_loop, (state, init_diag, init_log_accum), replay_keys
        )
        grad_norm_mean = final_diag.grad_norm_sum / total_steps
        diagnostics = {
            "scalars": {
                "Diagnostics/param/rms": final_diag.param_rms,
                "Diagnostics/grad/norm_mean": grad_norm_mean,
                "Diagnostics/grad/norm_max": final_diag.grad_norm_max,
                "Diagnostics/grad/agg_norm_mean": grad_norm_mean,
                "Diagnostics/grad/agg_norm_max": final_diag.grad_norm_max,
                "Diagnostics/update/rms": final_diag.update_rms_sum / total_steps,
                "Diagnostics/update/to_param_ratio": final_diag.relative_update_sum / total_steps,
                "Diagnostics/health/nonfinite_count": final_diag.max_nonfinite_count,
                "Diagnostics/health/skipped_steps": get_skipped_nonfinite_steps(
                    new_state.opt_state
                ),
                TARGET_GAP_BEFORE_TAG: target_online_gap(new_state),
            },
            "histograms": {
                "Diagnostics/param/layer_rms": final_diag.param_leaf_rms,
                "Diagnostics/grad/layer_rms": final_diag.grad_leaf_rms_sum / total_steps,
                "Diagnostics/update/layer_rms": final_diag.update_leaf_rms_sum / total_steps,
                "Diagnostics/update/layer_to_param_ratio": (
                    final_diag.relative_update_leaf_sum / total_steps
                ),
            },
        }
        log_infos = jax.tree_util.tree_map(
            lambda acc, struct: _finalize_log_leaf(acc, struct, total_steps),
            final_log_accum,
            log_info_struct,
            is_leaf=_is_log_accum_leaf,
        )
        return new_state, final_diag.loss_sum / total_steps, log_infos, diagnostics

    if n_devices > 1:
        mapped_train = jax.pmap(train, in_axes=(0, 0, None), axis_name="devices")
        return _PmapTrainFn(mapped_train, n_devices)

    return jax.jit(train, donate_argnums=(2,))


class _PmapTrainFn:
    """Data-parallel train callable exposing ``.lower`` for compile-only warmup."""

    def __init__(self, mapped_train: Any, n_devices: int) -> None:
        self._mapped_train = mapped_train
        self._n_devices = n_devices

    def lower(
        self,
        key: chex.PRNGKey,
        dataset: dict[str, chex.Array],
        state: TrainStateExtended,
    ) -> Any:
        keys = jax.random.split(key, self._n_devices)
        return self._mapped_train.lower(keys, dataset, state)

    def __call__(
        self,
        key: chex.PRNGKey,
        dataset: dict[str, chex.Array],
        state: TrainStateExtended,
    ):
        keys = jax.random.split(key, self._n_devices)
        new_state, loss, log_infos, diagnostics = self._mapped_train(keys, dataset, state)
        return (
            jax.tree_util.tree_map(lambda xs: xs[0], new_state),
            jnp.mean(loss),
            log_infos,
            jax.tree_util.tree_map(lambda xs: xs[0], diagnostics),
        )
