import math
import os
from pathlib import Path
from typing import Any, Callable, Dict

import jax
import jax.numpy as jnp
import numpy as np
from puxle import Puzzle
from puxle.benchmark import Benchmark

from cli.evaluation_runner import build_stage0_eval_set
from config.pydantic_models import DistTrainOptions, PuzzleOptions
from helpers.config_printer import print_config
from helpers.eval_accuracy import ModelAccuracyEvaluator
from helpers.eval_reporter import EvalReporter
from helpers.jax_compile import compile_with_example
from helpers.logger import create_logger
from helpers.metrics import AccuracyReport
from helpers.rich_progress import trange
from heuristic.neuralheuristic.neuralheuristic_base import NeuralHeuristic
from heuristic.neuralheuristic.target_dataset_builder import (
    get_heuristic_dataset_builder,
)
from qfunction.neuralq.neuralq_base import NeuralQFunction
from qfunction.neuralq.target_dataset_builder import get_qfunction_dataset_builder
from train_util.distance_train_builder import distance_train_builder
from train_util.distance_train_builder import target_online_gap as _target_online_gap
from train_util.optimizer import get_learning_rate, init_optimizer_state
from train_util.sampling import make_diffusion_step_selector
from train_util.train_logs import (
    LOSS_DIFF_LOG_NAME,
    PRED_LOG_NAME,
    TARGET_GAP_BEFORE_TAG,
    TrainLogInfo,
)
from train_util.train_state import hard_update_target, soft_update_target
from train_util.util import AdaptiveBackupNoiseTracker

from ..config_utils import enrich_config
from .train_session import (
    TrainingEvalContext,
    finalize_training,
    init_train_key,
    resolve_eval_context,
    run_training_eval,
    setup_train_state,
)

# Compile the host-side diagnostic without changing the training graph.
target_online_gap = jax.jit(_target_online_gap)


def _should_update_hard_target(
    *,
    iteration: int,
    last_update_iteration: int,
    update_interval: int,
    force_update_interval: int,
    loss,
    loss_threshold: float,
) -> bool:
    regular_update = iteration > 0 and iteration % update_interval == 0
    force_update = iteration - last_update_iteration >= force_update_interval
    return force_update or (regular_update and bool(loss <= loss_threshold))


def _resolve_per_device_batch_sizes(
    dataset_batch_size: int,
    train_minibatch_size: int,
    n_devices: int,
) -> tuple[int, int]:
    """Shard global dataset and training minibatch sizes evenly across devices."""
    if n_devices <= 0:
        raise ValueError(f"n_devices must be positive, got {n_devices}.")
    if dataset_batch_size <= 0 or dataset_batch_size % n_devices != 0:
        raise ValueError(
            f"dataset_batch_size ({dataset_batch_size}) must be a positive multiple of "
            f"n_devices ({n_devices})."
        )
    if train_minibatch_size <= 0 or train_minibatch_size % n_devices != 0:
        raise ValueError(
            f"train_minibatch_size ({train_minibatch_size}) must be a positive multiple of "
            f"n_devices ({n_devices})."
        )
    return dataset_batch_size // n_devices, train_minibatch_size // n_devices


def _should_sync_warmup_transition(
    label: str,
    iteration: int,
    diffusion_warmup_steps: int,
) -> bool:
    return (
        label == "warmup_td"
        and diffusion_warmup_steps > 0
        and iteration == diffusion_warmup_steps - 1
    )


_TARGET_MEAN_TAG = "Metrics/target/mean"
_TD_ERROR_RMS_TAG = "Metrics/td_error/rms"


@jax.jit
def _distance_scalars(
    log_info_leaves: list[TrainLogInfo], target: jax.Array
) -> tuple[dict[str, jax.Array], tuple[jax.Array, ...]]:
    finite_mask = jnp.isfinite(target)
    finite_f = finite_mask.astype(jnp.float32)
    valid_count = jnp.sum(finite_f)
    denom = jnp.maximum(valid_count, 1.0)
    target_f32 = target.astype(jnp.float32)
    safe_target = jnp.where(finite_mask, target_f32, 0.0)
    target_mean = jnp.sum(safe_target) / denom
    target_var = jnp.sum(jnp.where(finite_mask, (safe_target - target_mean) ** 2, 0.0)) / denom
    target_std = jnp.sqrt(jnp.maximum(target_var, 0.0))
    target_p95 = jnp.where(
        valid_count > 0.0,
        jnp.nanpercentile(jnp.where(finite_mask, target_f32, jnp.nan), 95),
        0.0,
    )
    scalars = {
        _TARGET_MEAN_TAG: target_mean,
        "Metrics/target/std": target_std,
        "Metrics/target/p95": target_p95,
    }
    td_error = next((info for info in log_info_leaves if info.name == LOSS_DIFF_LOG_NAME), None)
    if td_error is not None:
        scalars[_TD_ERROR_RMS_TAG] = td_error.rms
        scalars["Metrics/td_error/p95"] = jnp.percentile(jnp.abs(td_error.data), 95)
    prediction = next((info for info in log_info_leaves if info.name == PRED_LOG_NAME), None)
    if prediction is not None:
        scalars["Metrics/pred/std"] = prediction.std
        scalars["Metrics/pred/p95"] = jnp.percentile(prediction.data, 95)
    return scalars, tuple(info.mean for info in log_info_leaves if info.log_mean)


@jax.jit
def _td_error_variance(log_info_leaves: list[TrainLogInfo]) -> jax.Array:
    td_error = next((info for info in log_info_leaves if info.name == LOSS_DIFF_LOG_NAME), None)
    if td_error is None:
        return jnp.asarray(float("nan"), dtype=jnp.float32)
    return jnp.asarray(td_error.variance, dtype=jnp.float32)


@jax.jit
def _pack_scalar_values(groups: tuple[tuple[jax.Array, ...], ...]) -> tuple[jax.Array, ...]:
    return tuple(jnp.stack(values) for values in groups)


def _get_scalar_values(
    values: tuple[
        jax.Array,
        jax.Array,
        dict[str, jax.Array],
        dict[str, jax.Array],
        tuple[jax.Array, ...],
        jax.Array,
        jax.Array,
    ],
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    tuple[np.ndarray, ...],
    np.ndarray,
    np.ndarray,
]:
    leaves, structure = jax.tree.flatten(values)
    groups: dict[np.dtype, list[int]] = {}
    for index, leaf in enumerate(leaves):
        if leaf.shape != ():
            raise ValueError(f"Expected a scalar at logging boundary, got {leaf.shape}")
        groups.setdefault(np.dtype(leaf.dtype), []).append(index)
    # Keep integer diagnostics exact and enqueue every dtype group before transferring.
    host_vectors = jax.device_get(
        _pack_scalar_values(tuple(tuple(leaves[index] for index in ids) for ids in groups.values()))
    )
    host_leaves: dict[int, np.ndarray] = {}
    for vector, indices in zip(host_vectors, groups.values(), strict=True):
        for position, index in enumerate(indices):
            host_leaves[index] = vector[position : position + 1].reshape(())
    return structure.unflatten([host_leaves[index] for index in range(len(leaves))])


def _run_distance_training(
    *,
    puzzle: Puzzle,
    puzzle_opts: PuzzleOptions,
    search_model,
    search_model_name: str,
    model_config: Dict[str, Any],
    puzzle_name: str,
    puzzle_bundle,
    train_options: DistTrainOptions,
    k_max: int,
    target_keys: tuple[str, ...],
    dataset_builder: Callable,
    steps: int,
    config_title: str,
    config_key: str,
    logger_suffix: str,
    progress_title: str,
    save_prefix: str,
    include_loss_in_progress: bool = False,
    dataset_extra_kwargs: dict[str, Any] | None = None,
    **kwargs,
):
    del kwargs
    eval_options = train_options.eval_options
    eval_puzzle, eval_puzzle_name, eval_puzzle_opts, eval_kwargs = resolve_eval_context(
        puzzle, puzzle_name, puzzle_opts, puzzle_bundle
    )
    n_devices = jax.local_device_count() if train_options.multi_device else 1
    per_device_dataset_batch_size, per_device_train_minibatch_size = (
        _resolve_per_device_batch_sizes(
            train_options.dataset_batch_size,
            train_options.train_minibatch_size,
            n_devices,
        )
    )
    update_interval = train_options.update_interval
    force_update_interval = train_options.force_update_interval
    one_iter_size = math.ceil(per_device_dataset_batch_size / per_device_train_minibatch_size)
    total_gradient_updates = steps * one_iter_size * train_options.replay_ratio
    soft_update_tau = 1.0 / update_interval if train_options.use_soft_update else 0.0

    runtime_meta = search_model.runtime_metadata
    if runtime_meta.get("checkpoint_path"):
        print(
            f"Warm-starting weights from checkpoint: {runtime_meta['checkpoint_path']} "
            "(optimizer/LR fresh; source file read-only)"
        )
    else:
        blueprint_label = runtime_meta.get("blueprint_source") or "blueprint"
        print(f"Fresh training from blueprint: {blueprint_label}")

    need_eval_set = train_options.accuracy_eval_count > 0 or (
        train_options.eval_count > 0 and eval_options.num_eval != 0
    )
    eval_set = None
    if need_eval_set:
        raw_benchmark = eval_kwargs.get("benchmark")
        raw_benchmark_name = eval_kwargs.get("benchmark_name")
        raw_benchmark_args = eval_kwargs.get("benchmark_args")
        eval_set = build_stage0_eval_set(
            eval_puzzle,
            benchmark=raw_benchmark if isinstance(raw_benchmark, Benchmark) else None,
            benchmark_name=raw_benchmark_name if isinstance(raw_benchmark_name, str) else None,
            benchmark_args=raw_benchmark_args if isinstance(raw_benchmark_args, dict) else None,
            k_max=k_max,
            using_hindsight_target=train_options.using_hindsight_target,
        )

    derived_parameters: dict[str, Any] = {
        "training_loop_iterations": steps,
        "total_gradient_updates": total_gradient_updates,
        "per_device_dataset_batch_size": per_device_dataset_batch_size,
        "per_device_train_minibatch_size": per_device_train_minibatch_size,
        "update_interval_outer_iterations": update_interval,
        "force_update_interval_outer_iterations": force_update_interval,
        "soft_update_tau": soft_update_tau,
        "n_devices": n_devices,
    }
    if eval_set is not None:
        derived_parameters["eval_set"] = eval_set.summary_metadata()

    config = {
        "puzzle_options": puzzle_opts,
        search_model_name: search_model.__class__.__name__,
        f"{search_model_name}_metadata": search_model.display_metadata(),
        "train_options": train_options,
        "eval_options": eval_options,
        config_key: model_config,
        "derived_parameters": derived_parameters,
    }
    print_config(config_title, enrich_config(config))
    log_dir_base = train_options.logger_project or f"{puzzle_name}-{logger_suffix}"
    logger = create_logger(
        train_options.logger,
        log_dir_base,
        config,
        run_name=train_options.run_name,
    )
    reporter = EvalReporter(logger)
    key = init_train_key(train_options)
    key, _ = jax.random.split(key)

    if n_devices > 1:
        print(f"Training with {n_devices} devices")

    model, optimizer, state = setup_train_state(
        search_model,
        train_options,
        steps=steps,
        one_iter_size=one_iter_size,
    )

    train_fn = distance_train_builder(
        minibatch_size=per_device_train_minibatch_size,
        model=model,
        optimizer=optimizer,
        preproc_fn=search_model.pre_process,
        target_keys=target_keys,
        n_devices=n_devices,
        loss_type=train_options.loss,
        loss_args=train_options.loss_args,
        replay_ratio=train_options.replay_ratio,
    )

    diffusion_warmup_steps = 0
    if train_options.label == "warmup_td":
        diffusion_warmup_steps = max(1, int(steps * train_options.warmup_ratio))

    is_diffusion_step_fn = make_diffusion_step_selector(
        label=train_options.label,
        diffusion_warmup_steps=diffusion_warmup_steps,
    )
    active_backup_scale = (
        train_options.sparsemax_scale
        if train_options.backup_operator == "sparsemax"
        else train_options.noisy_argmin_scale
    )
    backup_noise_tracker = AdaptiveBackupNoiseTracker(
        scale=0.0 if train_options.label == "diffusion" else active_backup_scale
    )

    dataset_kwargs = {
        "n_devices": n_devices,
        "temperature": train_options.temperature,
        "label": train_options.label,
        "diffusion_warmup_steps": diffusion_warmup_steps,
        "non_backtracking_steps": train_options.sampling_non_backtracking_steps,
        "diffusion_cap_slack": train_options.diffusion_cap_slack,
        "use_noisy_argmin": backup_noise_tracker.enabled,
        "backup_operator": train_options.backup_operator,
    }
    if dataset_extra_kwargs:
        dataset_kwargs.update(dataset_extra_kwargs)

    get_datasets = dataset_builder(
        puzzle,
        search_model.pre_process,
        model,
        per_device_dataset_batch_size,
        k_max,
        train_options.dataset_minibatch_size,
        train_options.using_hindsight_target,
        train_options.using_triangular_sampling,
        **dataset_kwargs,
    )

    print("warming up dataset + train function")
    dataset_key, train_key = jax.random.split(jax.random.PRNGKey(0))
    warmup_dataset = get_datasets(state, dataset_key, 0)
    warmup_dataset.pop("backup_shift_ms", None)
    compile_with_example(train_fn, train_key, warmup_dataset, state)
    del warmup_dataset

    eval_interval = (
        max(1, steps // train_options.eval_count) if train_options.eval_count > 0 else steps
    )
    accuracy_eval_interval = (
        max(1, steps // train_options.accuracy_eval_count)
        if train_options.accuracy_eval_count > 0
        else steps
    )

    accuracy_evaluator: ModelAccuracyEvaluator | None = None
    if eval_set is not None:
        accuracy_evaluator = ModelAccuracyEvaluator(
            search_model,
            eval_set,
            batch_size=train_options.train_minibatch_size,
        )

    pbar = trange(steps)
    eval_ctx = TrainingEvalContext(
        train_options=train_options,
        search_model=search_model,
        search_model_name=search_model_name,
        eval_puzzle=eval_puzzle,
        eval_puzzle_name=eval_puzzle_name,
        eval_puzzle_opts=eval_puzzle_opts,
        eval_kwargs=eval_kwargs,
        reporter=reporter,
        accuracy_evaluator=accuracy_evaluator,
        pbar=pbar,
    )
    last_update_iteration = 0
    latest_eval_mae: float | None = None

    zero_shift = jnp.zeros((), dtype=jnp.float32)
    for i in pbar:
        key, subkey = jax.random.split(key)
        is_diffusion_step = is_diffusion_step_fn(i)
        backup_noise_std = 0.0 if is_diffusion_step else backup_noise_tracker.current_std()
        dataset = get_datasets(state, subkey, i, backup_noise_std=backup_noise_std)
        raw_shift_ms = dataset.pop("backup_shift_ms", None)
        shift_ms_scalar = (
            zero_shift
            if raw_shift_ms is None
            else jnp.mean(jnp.asarray(raw_shift_ms, dtype=jnp.float32))
        )
        target = dataset["distance"]
        state, loss, log_infos, diagnostics = train_fn(key, dataset, state)
        del dataset
        log_info_leaves = jax.tree_util.tree_leaves(
            log_infos, is_leaf=lambda value: isinstance(value, TrainLogInfo)
        )
        (
            loss_value,
            lr,
            diagnostic_scalars,
            scalars,
            means,
            td_error_var,
            backup_shift_ms,
        ) = _get_scalar_values(
            (
                loss,
                get_learning_rate(state.opt_state),
                diagnostics["scalars"],
                *_distance_scalars(log_info_leaves, target),
                _td_error_variance(log_info_leaves),
                shift_ms_scalar,
            )
        )
        mean_log_infos = [info for info in log_info_leaves if info.log_mean]

        step_scalars: dict[str, float] = {
            info.mean_name: float(value) for info, value in zip(mean_log_infos, means, strict=True)
        }
        step_scalars.update({name: float(value) for name, value in diagnostic_scalars.items()})
        step_scalars.update({name: float(value) for name, value in scalars.items()})
        step_scalars["Diagnostics/lr"] = float(lr)
        if backup_noise_tracker.enabled:
            if train_options.backup_operator == "sparsemax":
                step_scalars["Metrics/sparsemax/tau"] = backup_noise_std
                step_scalars["Metrics/sparsemax/sigma_net_est"] = (
                    backup_noise_tracker.estimated_sigma
                )
            else:
                step_scalars["Metrics/noisy_argmin/std"] = backup_noise_std
                step_scalars["Metrics/noisy_argmin/sigma_net_est"] = (
                    backup_noise_tracker.estimated_sigma
                )
            if not is_diffusion_step:
                backup_noise_tracker.update(
                    td_error_var=float(td_error_var),
                    backup_shift_ms=float(backup_shift_ms),
                )

        discription_logs: dict[str, np.ndarray | float] = {"lr": lr}
        if include_loss_in_progress:
            discription_logs["loss"] = float(loss_value)
        discription_logs.update(
            {
                "target": float(scalars[_TARGET_MEAN_TAG]),
                **{
                    info.short_name: float(value)
                    for info, value in zip(mean_log_infos, means, strict=True)
                },
            }
        )
        if latest_eval_mae is not None:
            discription_logs["eval_mae"] = latest_eval_mae
        pbar.set_description(desc=progress_title, desc_dict=discription_logs)

        if i % 100 == 0:
            for v in log_info_leaves:
                if v.log_histogram:
                    logger.log_histogram(v.histogram_name, v.data, i)
            for name, values in diagnostics["histograms"].items():
                logger.log_histogram(name, values, i)
            target_np = np.asarray(target)
            finite_target = target_np[np.isfinite(target_np)]
            if finite_target.size > 0:
                logger.log_histogram("Metrics/target/dist", finite_target, i)

        target_updated = False
        if _should_sync_warmup_transition(train_options.label, i, diffusion_warmup_steps):
            # Sync target weights to the final diffusion weights before TD bootstrapping begins.
            state = hard_update_target(state, donate=n_devices == 1)
            last_update_iteration = i
            target_updated = True
        elif train_options.use_soft_update:
            state = soft_update_target(state, soft_update_tau, donate=n_devices == 1)
            target_updated = True
        elif _should_update_hard_target(
            iteration=i,
            last_update_iteration=last_update_iteration,
            update_interval=update_interval,
            force_update_interval=force_update_interval,
            loss=loss,
            loss_threshold=train_options.loss_threshold,
        ):
            state = hard_update_target(state, donate=n_devices == 1)
            if train_options.opt_state_reset:
                state = state.replace(opt_state=init_optimizer_state(optimizer, state.params))
            last_update_iteration = i
            target_updated = True

        # Emit all per-step training scalars in one batched call after the target-update block.
        step_scalars["Diagnostics/target_gap/after_update"] = float(
            target_online_gap(state)
            if target_updated or i == 0
            else diagnostic_scalars[TARGET_GAP_BEFORE_TAG]
        )
        logger.log_scalars(step_scalars, i)

        will_run_mid_eval = train_options.eval_count > 0 and i > 0 and i % eval_interval == 0
        will_run_mid_search = will_run_mid_eval and eval_options.num_eval != 0
        will_run_periodic_acc = (
            accuracy_evaluator is not None
            and train_options.accuracy_eval_count > 0
            and i % accuracy_eval_interval == 0
        )

        step_accuracy: AccuracyReport | None = None
        if will_run_periodic_acc:
            assert accuracy_evaluator is not None
            step_accuracy = accuracy_evaluator.evaluate(state.get_full_eval_params())
            if "mae" in step_accuracy.metrics:
                latest_eval_mae = float(step_accuracy.metrics["mae"])
                discription_logs["eval_mae"] = latest_eval_mae
                pbar.set_description(desc=progress_title, desc_dict=discription_logs)
            if not will_run_mid_search:
                reporter.log_accuracy_only(step_accuracy, step=i)

        if will_run_mid_eval:
            search_model.params = jax.tree.map(jnp.copy, state.get_full_eval_params())
            backup_path = os.path.join(logger.log_dir, f"{save_prefix}_{i}.pkl")
            search_model.save_model(path=backup_path)
            if will_run_mid_search:
                run_training_eval(
                    ctx=eval_ctx,
                    step=i,
                    eval_options=eval_options.light_eval_options,
                    output_dir=Path(logger.log_dir) / "evaluation" / f"step_{i}",
                    precomputed_accuracy=step_accuracy,
                )

    finalize_training(
        ctx=eval_ctx,
        state=state,
        save_prefix=save_prefix,
        steps=steps,
        eval_options=eval_options,
        logger=logger,
    )


def run_heuristic_training(
    puzzle: Puzzle,
    puzzle_opts: PuzzleOptions,
    heuristic: NeuralHeuristic,
    puzzle_name: str,
    puzzle_bundle,
    train_options: DistTrainOptions,
    k_max: int,
    heuristic_config: Dict[str, Any],
    **kwargs,
):
    steps = train_options.steps // train_options.replay_ratio
    _run_distance_training(
        puzzle=puzzle,
        puzzle_opts=puzzle_opts,
        search_model=heuristic,
        search_model_name="heuristic",
        model_config=heuristic_config,
        puzzle_name=puzzle_name,
        puzzle_bundle=puzzle_bundle,
        train_options=train_options,
        k_max=k_max,
        target_keys=("distance",),
        dataset_builder=get_heuristic_dataset_builder,
        steps=steps,
        config_title="Heuristic Training Configuration",
        config_key="heuristic_config",
        logger_suffix="dist-train",
        progress_title="Heuristic Training",
        save_prefix="heuristic",
        **kwargs,
    )


def run_qfunction_training(
    puzzle: Puzzle,
    puzzle_opts: PuzzleOptions,
    qfunction: NeuralQFunction,
    puzzle_name: str,
    puzzle_bundle,
    train_options: DistTrainOptions,
    k_max: int,
    q_config: Dict[str, Any],
    **kwargs,
):
    steps = train_options.steps
    _run_distance_training(
        puzzle=puzzle,
        puzzle_opts=puzzle_opts,
        search_model=qfunction,
        search_model_name="qfunction",
        model_config=q_config,
        puzzle_name=puzzle_name,
        puzzle_bundle=puzzle_bundle,
        train_options=train_options,
        k_max=k_max,
        target_keys=("distance", "action"),
        dataset_builder=get_qfunction_dataset_builder,
        steps=steps,
        config_title="Q-Function Training Configuration",
        config_key="q_config",
        logger_suffix="dist-q-train",
        progress_title="Q-Function Training",
        save_prefix="qfunction",
        include_loss_in_progress=True,
        dataset_extra_kwargs={"use_double_dqn": train_options.use_double_dqn},
        **kwargs,
    )
