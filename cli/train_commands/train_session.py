"""Shared session plumbing for the distance-training commands."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import jax
import numpy as np
from puxle import Puzzle
from rich.console import Console

from cli.config_utils import enrich_config
from cli.evaluation_runner import SearchSweepEvaluator, build_eval_config_payload
from config import benchmark_bundles, resolve_algorithm_for_component
from config.pydantic_models import DistTrainOptions, EvalOptions, PuzzleOptions
from helpers.capture import tee_console
from helpers.config_printer import print_config
from helpers.eval_accuracy import ModelAccuracyEvaluator
from helpers.eval_reporter import EvalReporter
from helpers.metrics import AccuracyReport
from neural_util.dtypes import INFERENCE_PARAM_DTYPE
from neural_util.param_manager import CheckpointTrainingMetadata, align_inference_params_dtype
from train_util.optimizer import setup_optimizer
from train_util.train_state import TrainStateExtended


def resolve_eval_context(
    puzzle: Puzzle,
    puzzle_name: str,
    puzzle_opts: PuzzleOptions,
    puzzle_bundle: Any,
) -> tuple[Puzzle, str, PuzzleOptions, dict[str, Any]]:
    eval_benchmark = getattr(puzzle_bundle, "eval_benchmark", None) if puzzle_bundle else None
    if not eval_benchmark:
        return puzzle, puzzle_name, puzzle_opts, {}

    benchmark_bundle = benchmark_bundles.get(eval_benchmark)
    if benchmark_bundle is None:
        raise ValueError(
            f"Eval benchmark '{eval_benchmark}' is not registered for puzzle '{puzzle_name}'."
        )

    benchmark_args = dict(benchmark_bundle.benchmark_args or {})
    benchmark_instance = benchmark_bundle.benchmark(**benchmark_args)

    eval_kwargs: dict[str, Any] = {
        "benchmark": benchmark_instance,
        "benchmark_name": eval_benchmark,
        "benchmark_args": benchmark_args,
        "benchmark_cli_options": {
            "sample_limit": None,
            "sample_ids": None,
        },
    }
    return (
        benchmark_instance.puzzle,
        eval_benchmark,
        PuzzleOptions(puzzle=eval_benchmark),
        eval_kwargs,
    )


def resolve_eval_search_entry(
    *,
    train_options: DistTrainOptions,
    search_model_name: str,
) -> tuple[str, Callable, dict[str, Any]]:
    metric = (train_options.eval_search_metric or "").strip()
    if search_model_name == "heuristic":
        metric = metric or "astar_d"
        expected_component = "heuristic"
    elif search_model_name == "qfunction":
        metric = metric or "qstar"
        expected_component = "qfunction"
    else:
        raise ValueError(f"Unknown search model name '{search_model_name}'.")

    try:
        resolution = resolve_algorithm_for_component(metric, expected_component)
    except KeyError as exc:
        raise ValueError(f"Invalid --eval-search-metric '{metric}'.") from exc
    except ValueError as exc:
        raise ValueError(
            f"Invalid --eval-search-metric '{metric}' for {search_model_name} training."
        ) from exc

    return resolution


def init_train_key(
    train_options: DistTrainOptions,
    *,
    log_step_offset: int = 0,
) -> tuple[jax.Array, int]:
    resolved_seed = (
        int(np.random.randint(0, 1000000)) if train_options.key == 0 else int(train_options.key)
    )
    key = jax.random.PRNGKey(resolved_seed)
    if train_options.experiment_stage == "td_from_warmup":
        # Separate Stage-2 trajectory sampling from Stage-1 even when --key is reused.
        key = jax.random.fold_in(key, 2)
    if log_step_offset > 0:
        key = jax.random.fold_in(key, int(log_step_offset))
    return key, resolved_seed


def setup_train_state(
    search_model: Any,
    train_options: DistTrainOptions,
    *,
    steps: int,
    one_iter_size: int,
    lr_step_offset: int = 0,
):
    """Split model params, build the optimizer and the initial TrainStateExtended."""
    model = search_model.model
    model_params = search_model.params
    params = model_params.get("params", model_params)
    batch_stats = model_params.get("batch_stats", None)

    optimizer, opt_state = setup_optimizer(
        params,
        steps,
        one_iter_size,
        train_options.optimizer,
        lr_init=train_options.learning_rate,
        weight_decay_size=train_options.weight_decay_size,
        replay_ratio=train_options.replay_ratio,
        lr_schedule=train_options.lr_schedule,
        min_lr_ratio=train_options.min_lr_ratio,
        agc_clip=train_options.agc_clip,
        optimizer_args=train_options.optimizer_args,
        lr_step_offset=lr_step_offset,
    )
    state = TrainStateExtended.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer,
        batch_stats=batch_stats,
        opt_state=opt_state,
    )
    return model, optimizer, state


@dataclass(frozen=True)
class TrainingEvalContext:
    """Shared evaluation session state passed across intermediate and final training evals."""

    train_options: DistTrainOptions
    search_model: Any
    search_model_name: str
    eval_puzzle: Puzzle
    eval_puzzle_name: str
    eval_puzzle_opts: PuzzleOptions
    eval_kwargs: dict[str, Any]
    reporter: EvalReporter
    accuracy_evaluator: ModelAccuracyEvaluator | None
    pbar: Any


def run_training_eval(
    *,
    ctx: TrainingEvalContext,
    step: int,
    eval_options: EvalOptions,
    output_dir: Path,
    precomputed_accuracy: AccuracyReport | None = None,
) -> None:
    """Compose Stage 1 + pure Stage 2 + Stage 3 for one intermediate or final training eval."""
    run_label, search_builder_fn, eval_builder_kwargs = resolve_eval_search_entry(
        train_options=ctx.train_options, search_model_name=ctx.search_model_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    console = Console()

    with ctx.pbar.pause():
        with tee_console(output_dir / "console.log"):
            config_title = f"{run_label.replace('_', ' ').title()} Evaluation Configuration"
            preview_payload = build_eval_config_payload(
                puzzle_opts=ctx.eval_puzzle_opts,
                search_model=ctx.search_model,
                search_model_name=ctx.search_model_name,
                run_label=run_label,
                eval_options=eval_options,
                benchmark_name=ctx.eval_kwargs.get("benchmark_name"),
                benchmark_args=ctx.eval_kwargs.get("benchmark_args"),
            )
            print_config(config_title, enrich_config(preview_payload))

            # Evaluate Stage 1 accuracy on fp32 master weights before allocating bf16
            # eval_params so _predict reuses the JIT compiled during periodic evals and
            # avoids VRAM overlap.
            accuracy_report = precomputed_accuracy
            if accuracy_report is None and ctx.accuracy_evaluator is not None:
                accuracy_report = ctx.accuracy_evaluator.evaluate(ctx.search_model.params)

            orig_params = ctx.search_model.params
            eval_params: Any = None
            try:
                if INFERENCE_PARAM_DTYPE is not None and orig_params is not None:
                    # Align 2D+ body weights to INFERENCE_PARAM_DTYPE (bf16) to match
                    # checkpoint serving (to_inference) while preserving batch_stats,
                    # 1D parameters, and HEAD_DTYPE subtrees in fp32.
                    eval_params = align_inference_params_dtype(orig_params, INFERENCE_PARAM_DTYPE)
                    ctx.search_model.params = eval_params

                evaluator = SearchSweepEvaluator(
                    puzzle=ctx.eval_puzzle,
                    puzzle_name=ctx.eval_puzzle_name,
                    search_model=ctx.search_model,
                    search_model_name=ctx.search_model_name,
                    search_builder_fn=search_builder_fn,
                    eval_options=eval_options,
                    puzzle_opts=ctx.eval_puzzle_opts,
                    node_metric_label=eval_builder_kwargs.get("node_metric_label"),
                    run_label=run_label,
                    uses_expansion_margin=bool(
                        eval_builder_kwargs.get("uses_expansion_margin", True)
                    ),
                    benchmark=ctx.eval_kwargs.get("benchmark"),
                    benchmark_name=ctx.eval_kwargs.get("benchmark_name"),
                    benchmark_cli_options=ctx.eval_kwargs.get("benchmark_cli_options"),
                    console=console,
                )
                search_report = evaluator.run()
            finally:
                ctx.search_model.params = orig_params
                del eval_params

            config_payload = build_eval_config_payload(
                puzzle_opts=ctx.eval_puzzle_opts,
                search_model=ctx.search_model,
                search_model_name=ctx.search_model_name,
                run_label=run_label,
                eval_options=eval_options,
                benchmark_name=ctx.eval_kwargs.get("benchmark_name"),
                benchmark_args=ctx.eval_kwargs.get("benchmark_args"),
                benchmark_meta=evaluator.benchmark_meta,
            )
            ctx.reporter.report_evaluation(
                output_dir=output_dir,
                config_payload=config_payload,
                accuracy_report=accuracy_report,
                search_report=search_report,
                step=step,
                emit_accuracy_scalars=ctx.train_options.accuracy_eval_count > 0,
                console=console,
                title_prefix=f"{ctx.eval_puzzle_name} | {run_label} (step {step})",
            )


def finalize_training(
    *,
    ctx: TrainingEvalContext,
    state: TrainStateExtended,
    save_prefix: str,
    steps: int,
    eval_options: EvalOptions,
    logger: Any,
    final_step: int | None = None,
    training_metadata: CheckpointTrainingMetadata | None = None,
    output_checkpoint: Path | None = None,
) -> None:
    """Save final checkpoint, run closing eval in ``evaluation/final/``, and close logger."""
    resolved_final_step = steps if final_step is None else final_step
    ctx.search_model.params = state.get_full_eval_params()
    backup_path = os.path.join(logger.log_dir, f"{save_prefix}_final.pkl")
    ctx.search_model.save_model(path=backup_path, training_metadata=training_metadata)
    print(f"Saved final checkpoint to: {backup_path}")
    if output_checkpoint is not None and output_checkpoint.resolve() != Path(backup_path).resolve():
        ctx.search_model.save_model(
            path=str(output_checkpoint), training_metadata=training_metadata
        )
        print(f"Saved final checkpoint to output path: {output_checkpoint}")
    logger.log_artifact(backup_path, f"{save_prefix}_final", "model")

    ran_final_search_eval = ctx.train_options.eval_count > 0 and eval_options.num_eval != 0
    if ran_final_search_eval:
        run_training_eval(
            ctx=ctx,
            step=resolved_final_step,
            eval_options=eval_options,
            output_dir=Path(logger.log_dir) / "evaluation" / "final",
        )
    elif ctx.accuracy_evaluator is not None and ctx.train_options.accuracy_eval_count > 0:
        final_accuracy = ctx.accuracy_evaluator.evaluate(ctx.search_model.params)
        ctx.reporter.log_accuracy_only(final_accuracy, step=resolved_final_step)

    logger.close()
