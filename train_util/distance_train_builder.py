"""Shared distance-style neural trainer."""

from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple

import chex
import jax
import jax.numpy as jnp
import optax

from neural_util.basemodel import DistanceModel
from train_util.optimizer import get_eval_params, get_skipped_nonfinite_steps
from train_util.sampling import minibatch_datasets, take_rows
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


def _weighted_row_moments(
    data_f32: chex.Array, weights: chex.Array, minibatch_size: int
) -> tuple[chex.Array, chex.Array]:
    if data_f32.ndim >= 1 and data_f32.shape[0] == minibatch_size:
        row_vals = (
            jnp.mean(data_f32, axis=tuple(range(1, data_f32.ndim)))
            if data_f32.ndim > 1
            else data_f32
        )
        w_sum = jnp.maximum(jnp.sum(weights), jnp.float32(1e-8))
        batch_mean = jnp.sum(row_vals * weights) / w_sum
        batch_var = jnp.sum(weights * jnp.square(row_vals - batch_mean)) / w_sum
        return batch_mean, batch_var
    batch_mean = jnp.mean(data_f32)
    batch_var = (
        jnp.zeros((), dtype=jnp.float32)
        if data_f32.size <= 1
        else jnp.mean(jnp.square(data_f32 - batch_mean))
    )
    return batch_mean, batch_var


def _update_weighted_log_leaf(
    acc_leaf: Any,
    step_leaf: Any,
    weights: chex.Array,
    batch_has_active: chex.Array,
    active_count: chex.Array,
    is_sample_batch: chex.Array,
    minibatch_size: int,
) -> Any:
    if isinstance(acc_leaf, _MomentAccum):
        data_f32 = jnp.asarray(step_leaf.data, dtype=jnp.float32)
        batch_mean, batch_var = _weighted_row_moments(data_f32, weights, minibatch_size)
        delta = batch_mean - acc_leaf.mean
        safe_count = jnp.maximum(active_count, jnp.float32(1.0))
        new_mean = jnp.where(batch_has_active, acc_leaf.mean + delta / safe_count, acc_leaf.mean)
        new_m2 = jnp.where(
            batch_has_active,
            acc_leaf.m2 + batch_var + delta * (batch_mean - new_mean),
            acc_leaf.m2,
        )
        sample = jnp.where(
            is_sample_batch,
            jnp.asarray(step_leaf.data, dtype=acc_leaf.sample.dtype),
            acc_leaf.sample,
        )
        return _MomentAccum(mean=new_mean, m2=new_m2, sample=sample)
    if isinstance(acc_leaf, _MeanAccum):
        data_f32 = jnp.asarray(step_leaf.data, dtype=jnp.float32)
        batch_mean, _ = _weighted_row_moments(data_f32, weights, minibatch_size)
        return _MeanAccum(
            total=acc_leaf.total + jnp.where(batch_has_active, batch_mean, jnp.float32(0.0))
        )
    return jnp.where(
        batch_has_active,
        jnp.asarray(step_leaf, dtype=acc_leaf.dtype),
        acc_leaf,
    )


def _finalize_log_leaf(acc_leaf: Any, struct_leaf: Any, total_steps: int | chex.Array) -> Any:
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


def _init_diag_accum(params: Any) -> _DiagAccum:
    init_param_sq_sums, init_param_leaf_sizes, init_param_total_size = _tree_leaf_sq_sums(params)
    _, _, init_param_rms, init_param_leaf_rms = _sq_sums_to_stats(
        init_param_sq_sums, init_param_leaf_sizes, init_param_total_size
    )
    zero_f32 = jnp.zeros((), dtype=jnp.float32)
    zero_leaves = jnp.zeros_like(init_param_leaf_rms)
    return _DiagAccum(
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


def _build_diagnostics(
    new_state: TrainStateExtended,
    final_diag: _DiagAccum,
    step_denom: int | chex.Array,
    extra_scalars: dict[str, chex.Array] | None = None,
) -> dict[str, dict[str, chex.Array]]:
    grad_norm_mean = final_diag.grad_norm_sum / step_denom
    scalars: dict[str, chex.Array] = {
        "Diagnostics/param/rms": final_diag.param_rms,
        "Diagnostics/grad/norm_mean": grad_norm_mean,
        "Diagnostics/grad/norm_max": final_diag.grad_norm_max,
        "Diagnostics/grad/agg_norm_mean": grad_norm_mean,
        "Diagnostics/grad/agg_norm_max": final_diag.grad_norm_max,
        "Diagnostics/update/rms": final_diag.update_rms_sum / step_denom,
        "Diagnostics/update/to_param_ratio": final_diag.relative_update_sum / step_denom,
        "Diagnostics/health/nonfinite_count": final_diag.max_nonfinite_count,
        "Diagnostics/health/skipped_steps": get_skipped_nonfinite_steps(new_state.opt_state),
    }
    if extra_scalars is not None:
        scalars.update(extra_scalars)
    scalars[TARGET_GAP_BEFORE_TAG] = target_online_gap(new_state)
    return {
        "scalars": scalars,
        "histograms": {
            "Diagnostics/param/layer_rms": final_diag.param_leaf_rms,
            "Diagnostics/grad/layer_rms": final_diag.grad_leaf_rms_sum / step_denom,
            "Diagnostics/update/layer_rms": final_diag.update_leaf_rms_sum / step_denom,
            "Diagnostics/update/layer_to_param_ratio": (
                final_diag.relative_update_leaf_sum / step_denom
            ),
        },
    }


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
    weighted: bool = False,
):
    """Build a train step. Single-device calls consume the supplied training state."""
    # Omit the `weighted` keyword on the default unweighted path so monkeypatched
    # loss builders with the legacy 5-argument signature keep working.
    base_train_loss: Callable | None = (
        None
        if weighted
        else build_distance_train_loss(model, preproc_fn, loss_type, loss_args, n_devices=n_devices)
    )
    weighted_train_loss: Callable | None = (
        build_distance_train_loss(
            model, preproc_fn, loss_type, loss_args, n_devices=n_devices, weighted=True
        )
        if weighted
        else None
    )

    def train(key: chex.PRNGKey, dataset: dict[str, chex.Array], state: TrainStateExtended):
        solve_configs = dataset["solve_config"]
        states = dataset["state"]
        targets = tuple(dataset[name] for name in target_keys)
        data_size = targets[0].shape[0]

        has_sample_weight = "sample_weight" in dataset
        has_num_active = "num_active" in dataset
        if has_sample_weight != has_num_active:
            raise ValueError(
                "Weighted training datasets must include both 'sample_weight' and 'num_active'."
            )
        if weighted and not has_sample_weight:
            raise ValueError(
                "weighted=True requires dataset keys 'sample_weight' and 'num_active'."
            )
        use_weighted = weighted or has_sample_weight

        def _minibatch_shape(tree: Any) -> Any:
            return jax.tree.map(
                lambda leaf: jax.ShapeDtypeStruct((minibatch_size, *leaf.shape[1:]), leaf.dtype),
                tree,
            )

        def apply_step(
            cur_state: TrainStateExtended,
            step_key: chex.PRNGKey,
            diag: _DiagAccum,
            loss_fn: Callable,
            solve_configs_b: Any,
            states_b: Any,
            loss_args_b: tuple[Any, ...],
            local_loss_active: chex.Array | None = None,
            sum_across_devices: bool = False,
        ) -> tuple[TrainStateExtended, Any, _DiagAccum]:
            (loss, (new_batch_stats, log_infos)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                cur_state.params,
                cur_state.batch_stats,
                solve_configs_b,
                states_b,
                *loss_args_b,
                step_key,
            )

            if n_devices > 1:
                if sum_across_devices:
                    loss = jax.lax.psum(loss, axis_name="devices")
                    grads = jax.lax.psum(grads, axis_name="devices")
                else:
                    grads = jax.lax.pmean(grads, axis_name="devices")

            grad_sq_sums, grad_leaf_sizes, grad_total_size = _tree_leaf_sq_sums(grads)
            grad_sq_total, grad_norm, _, grad_leaf_rms = _sq_sums_to_stats(
                grad_sq_sums, grad_leaf_sizes, grad_total_size
            )

            updates, opt_state = optimizer.update(
                grads, cur_state.opt_state, params=cur_state.params
            )
            params = optax.apply_updates(cur_state.params, updates)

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
            nonfinite_count = tree_nonfinite + (~jnp.isfinite(loss)).astype(jnp.int32)

            relative_update = update_rms / (diag.param_rms + _METRIC_EPSILON)
            relative_update_leaf = update_leaf_rms / (diag.param_leaf_rms + _METRIC_EPSILON)
            loss_f32 = jnp.asarray(loss, dtype=jnp.float32)
            count_inc = (
                jnp.float32(1.0)
                if local_loss_active is None
                else local_loss_active.astype(jnp.float32)
            )

            new_diag = _DiagAccum(
                loss_sum=diag.loss_sum + loss_f32,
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
                step_count=diag.step_count + count_inc,
            )
            new_state = cur_state.replace(
                params=params,
                batch_stats=new_batch_stats,
                opt_state=opt_state,
                step=cur_state.step + 1,
            )
            return new_state, log_infos, new_diag

        init_diag = _init_diag_accum(state.params)

        if not use_weighted:
            assert base_train_loss is not None
            batch_size = math.ceil(data_size / minibatch_size)
            total_steps = replay_ratio * batch_size
            _, (_, log_info_struct) = jax.eval_shape(
                base_train_loss,
                state.params,
                state.batch_stats,
                _minibatch_shape(solve_configs),
                _minibatch_shape(states),
                *(_minibatch_shape(target) for target in targets),
                key,
            )
            init_log_accum = jax.tree_util.tree_map(
                _init_log_leaf, log_info_struct, is_leaf=_is_log_accum_leaf
            )

            def train_loop(carry, batched_dataset):
                cur_state, cur_key, diag, log_accum = carry
                step_key, next_key = jax.random.split(cur_key)
                solve_configs_b, states_b, *target_batches = batched_dataset
                new_state, log_infos, new_diag = apply_step(
                    cur_state,
                    step_key,
                    diag,
                    base_train_loss,
                    solve_configs_b,
                    states_b,
                    tuple(target_batches),
                )
                new_log_accum = jax.tree_util.tree_map(
                    lambda acc, step: _update_log_leaf(acc, step, new_diag.step_count),
                    log_accum,
                    log_infos,
                    is_leaf=_is_log_accum_leaf,
                )
                return (new_state, next_key, new_diag, new_log_accum), None

            def replay_loop(carry, replay_key):
                cur_state, diag, log_accum = carry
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
                (cur_state, _, diag, log_accum), _ = jax.lax.scan(
                    train_loop,
                    (cur_state, key_train, diag, log_accum),
                    batched,
                )
                return (cur_state, diag, log_accum), None

            replay_keys = jax.random.split(key, replay_ratio)
            (new_state, final_diag, final_log_accum), _ = jax.lax.scan(
                replay_loop, (state, init_diag, init_log_accum), replay_keys
            )
            diagnostics = _build_diagnostics(new_state, final_diag, total_steps)
            log_infos = jax.tree_util.tree_map(
                lambda acc, struct: _finalize_log_leaf(acc, struct, total_steps),
                final_log_accum,
                log_info_struct,
                is_leaf=_is_log_accum_leaf,
            )
            return new_state, final_diag.loss_sum / total_steps, log_infos, diagnostics

        active_train_loss = (
            weighted_train_loss
            if weighted_train_loss is not None
            else build_distance_train_loss(
                model, preproc_fn, loss_type, loss_args, n_devices=n_devices, weighted=True
            )
        )
        weights = jnp.asarray(dataset["sample_weight"], dtype=jnp.float32).reshape((-1,))
        if weights.shape[0] != data_size:
            raise ValueError(
                f"sample_weight length ({weights.shape[0]}) must match dataset length ({data_size})."
            )
        n_active = jnp.clip(
            jnp.asarray(dataset["num_active"], dtype=jnp.int32).reshape(()),
            jnp.int32(0),
            jnp.int32(data_size),
        )
        n_active_safe = jnp.maximum(n_active, jnp.int32(1))
        local_active_batches = jnp.maximum(
            (n_active + minibatch_size - 1) // minibatch_size, jnp.int32(1)
        )
        # Synchronize while_loop trip counts across devices so collectives inside the body cannot deadlock.
        sync_active_batches = (
            jax.lax.pmax(local_active_batches, axis_name="devices")
            if n_devices > 1
            else local_active_batches
        )
        iota = jnp.arange(data_size, dtype=jnp.int32)
        active_weights = jnp.where(iota < n_active, weights, jnp.float32(0.0))
        local_weight_sum = jnp.sum(active_weights, dtype=jnp.float32)
        global_weight_sum = (
            jax.lax.psum(local_weight_sum, axis_name="devices")
            if n_devices > 1
            else local_weight_sum
        )
        # Scale weights globally by sync_active_batches / global_weight_sum so summing
        # weighted losses across devices preserves exact multiplicity ratios across minibatches
        # and shards, and yields the exact dataset-weighted mean over each epoch.
        weight_scale = jnp.where(
            global_weight_sum > jnp.float32(0.0),
            sync_active_batches.astype(jnp.float32)
            / jnp.maximum(global_weight_sum, jnp.float32(1e-8)),
            jnp.float32(0.0),
        )
        norm_weights = active_weights * weight_scale
        # Prefer the penultimate local batch so histogram logs come from a full unwrapped batch
        # whenever at least two active batches exist.
        sample_batch_idx = jnp.maximum(local_active_batches - jnp.int32(2), jnp.int32(0))

        _, (_, log_info_struct) = jax.eval_shape(
            active_train_loss,
            state.params,
            state.batch_stats,
            _minibatch_shape(solve_configs),
            _minibatch_shape(states),
            *(_minibatch_shape(target) for target in targets),
            jax.ShapeDtypeStruct((minibatch_size,), jnp.float32),
            key,
        )
        init_log_accum = jax.tree_util.tree_map(
            _init_log_leaf, log_info_struct, is_leaf=_is_log_accum_leaf
        )

        def weighted_replay_loop(carry, replay_key):
            cur_state, diag, log_accum = carry
            key_replay, key_train = jax.random.split(replay_key)
            # Active rows draw 31-bit keys strictly below the 0xFFFFFFFF sentinel so argsort
            # places a uniform random permutation of [0, n_active) in perm[:n_active].
            rand_keys = jax.random.bits(key_replay, shape=(data_size,), dtype=jnp.uint32) >> (
                jnp.uint32(1)
            )
            sort_keys = jnp.where(iota < n_active, rand_keys, jnp.uint32(0xFFFFFFFF))
            perm = jnp.argsort(sort_keys)

            def cond_fn(loop_carry):
                return loop_carry[0] < sync_active_batches

            def body_fn(loop_carry):
                batch_idx, loop_state, loop_key, loop_diag, loop_log_accum = loop_carry
                step_key, next_key = jax.random.split(loop_key)
                raw_pos = batch_idx * minibatch_size + jnp.arange(minibatch_size, dtype=jnp.int32)
                in_range = raw_pos < n_active
                # Wrap tail positions modulo n_active so padded rows stay valid inputs, while
                # zeroing their weights removes gradient contribution and masks them out of BatchNorm.
                safe_pos = jnp.where(in_range, raw_pos, raw_pos % n_active_safe)
                idx = perm[safe_pos]
                sc_b = take_rows(solve_configs, idx)
                st_b = take_rows(states, idx)
                tgt_b = tuple(take_rows(t, idx) for t in targets)
                raw_w_b = jnp.where(in_range, active_weights[idx], jnp.float32(0.0))
                norm_w_b = jnp.where(in_range, norm_weights[idx], jnp.float32(0.0))
                batch_has_active = jnp.any(raw_w_b > jnp.float32(0.0))

                next_state, step_log_infos, next_diag = apply_step(
                    loop_state,
                    step_key,
                    loop_diag,
                    active_train_loss,
                    sc_b,
                    st_b,
                    (*tgt_b, norm_w_b),
                    local_loss_active=batch_has_active,
                    sum_across_devices=True,
                )
                is_sample_batch = batch_idx == sample_batch_idx
                next_log_accum = jax.tree_util.tree_map(
                    lambda acc, step_leaf: _update_weighted_log_leaf(
                        acc,
                        step_leaf,
                        raw_w_b,
                        batch_has_active,
                        next_diag.step_count,
                        is_sample_batch,
                        minibatch_size,
                    ),
                    loop_log_accum,
                    step_log_infos,
                    is_leaf=_is_log_accum_leaf,
                )
                return (
                    batch_idx + jnp.int32(1),
                    next_state,
                    next_key,
                    next_diag,
                    next_log_accum,
                )

            _, final_state, _, final_diag, final_log_accum = jax.lax.while_loop(
                cond_fn,
                body_fn,
                (jnp.int32(0), cur_state, key_train, diag, log_accum),
            )
            return (final_state, final_diag, final_log_accum), None

        replay_keys = jax.random.split(key, replay_ratio)
        (new_state, final_diag, final_log_accum), _ = jax.lax.scan(
            weighted_replay_loop, (state, init_diag, init_log_accum), replay_keys
        )
        log_denom = jnp.maximum(final_diag.step_count, jnp.float32(1.0))
        step_denom = jnp.maximum(
            (sync_active_batches * jnp.int32(replay_ratio)).astype(jnp.float32),
            jnp.float32(1.0),
        )
        diagnostics = _build_diagnostics(
            new_state,
            final_diag,
            step_denom,
            extra_scalars={
                "Diagnostics/train/active_unique_ratio": n_active.astype(jnp.float32)
                / jnp.float32(max(data_size, 1)),
                "Diagnostics/train/active_batches": sync_active_batches,
            },
        )
        log_infos = jax.tree_util.tree_map(
            lambda acc, struct: _finalize_log_leaf(acc, struct, log_denom),
            final_log_accum,
            log_info_struct,
            is_leaf=_is_log_accum_leaf,
        )
        return new_state, final_diag.loss_sum / step_denom, log_infos, diagnostics

    if n_devices > 1:
        mapped_train = jax.pmap(train, in_axes=(0, 0, None), axis_name="devices")

        def pmap_train(key, dataset, state):
            keys = jax.random.split(key, n_devices)
            new_state, loss, log_infos, diagnostics = mapped_train(keys, dataset, state)
            reduced_scalars: dict[str, chex.Array] = {}
            for name, value in diagnostics["scalars"].items():
                if name == "Diagnostics/train/active_unique_ratio":
                    reduced_scalars[name] = jnp.mean(value, axis=0)
                elif name == "Diagnostics/health/nonfinite_count":
                    reduced_scalars[name] = jnp.max(value, axis=0)
                else:
                    reduced_scalars[name] = value[0]
            reduced_diagnostics = {
                "scalars": reduced_scalars,
                "histograms": jax.tree_util.tree_map(lambda xs: xs[0], diagnostics["histograms"]),
            }
            return (
                jax.tree_util.tree_map(lambda xs: xs[0], new_state),
                jnp.mean(loss),
                log_infos,
                reduced_diagnostics,
            )

        return pmap_train

    return jax.jit(train, donate_argnums=(2,))
