"""Shared session plumbing for the distance-training commands."""

import os
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from puxle import Puzzle

from cli.evaluation_runner import run_evaluation_sweep
from config import benchmark_bundles, resolve_algorithm_for_component
from config.pydantic_models import DistTrainOptions, PuzzleOptions
from helpers.eval_set import DistanceEvalSet
from helpers.metrics import compute_distance_accuracy_metrics
from train_util.optimizer import setup_optimizer
from train_util.train_state import TrainStateExtended


def resolve_eval_context(
    puzzle: Puzzle,
    puzzle_name: str,
    puzzle_opts: PuzzleOptions,
    puzzle_bundle,
):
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

    eval_kwargs = {
        "benchmark": benchmark_instance,
        "benchmark_name": eval_benchmark,
        "benchmark_bundle": benchmark_bundle,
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
) -> tuple[str, Callable, dict]:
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


def init_train_key(train_options: DistTrainOptions) -> jax.Array:
    return jax.random.PRNGKey(
        np.random.randint(0, 1000000) if train_options.key == 0 else train_options.key
    )


def setup_train_state(
    search_model,
    train_options: DistTrainOptions,
    *,
    n_devices: int,
    steps: int,
    one_iter_size: int,
):
    """Split model params, build the optimizer and the initial TrainStateExtended."""
    model = search_model.model
    model_params = search_model.params
    params = model_params.get("params", model_params)
    batch_stats = model_params.get("batch_stats", None)

    optimizer, opt_state = setup_optimizer(
        params,
        n_devices,
        steps,
        one_iter_size,
        train_options.optimizer,
        lr_init=train_options.learning_rate,
        weight_decay_size=train_options.weight_decay_size,
    )
    state = TrainStateExtended.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer,
        batch_stats=batch_stats,
        opt_state=opt_state,
    )
    return model, optimizer, state


def build_lightweight_mae_evaluator(
    search_model: Any,
    eval_set: DistanceEvalSet,
    *,
    batch_size: int,
) -> Callable[[dict[str, Any]], dict[str, float] | None]:
    """Pre-encode a frozen eval snapshot and return a JIT-compiled accuracy evaluator.

    Pads the trailing chunk by repeating the last valid input so norm layers never see
    degenerate all-zero rows, then slices predictions back to ``n_valid`` before metrics.
    """
    n_valid = int(eval_set.distances.shape[0])
    if n_valid == 0:
        raise ValueError("DistanceEvalSet must contain at least one state.")

    chunk_size = max(1, min(int(batch_size), 8192, n_valid))
    num_chunks = (n_valid + chunk_size - 1) // chunk_size
    padded_total = num_chunks * chunk_size
    pad_count = padded_total - n_valid

    x_eval = jax.jit(jax.vmap(search_model.pre_process))(eval_set.solve_configs, eval_set.states)
    if pad_count > 0:
        pad_rows = jnp.repeat(x_eval[-1:], pad_count, axis=0)
        x_eval = jnp.concatenate([x_eval, pad_rows], axis=0)
    x_chunks = x_eval.reshape((num_chunks, chunk_size, *x_eval.shape[1:]))

    model = search_model.model
    is_qfunction = search_model.role == "qfunction"

    @jax.jit
    def _predict(eval_params: dict[str, Any]) -> jax.Array:
        def _chunk_forward(_carry: None, x_chunk: jax.Array) -> tuple[None, jax.Array]:
            raw = model.apply(
                eval_params,
                x_chunk,
                training=False,
                rngs={"params": jax.random.PRNGKey(0)},
            )
            values = search_model.post_process(raw)
            if is_qfunction:
                values = jnp.min(values, axis=-1)
            return None, jnp.asarray(values, dtype=jnp.float32).reshape((-1,))

        _, chunk_preds = jax.lax.scan(_chunk_forward, None, x_chunks)
        return chunk_preds.reshape((-1,))

    def _evaluate(eval_params: dict[str, Any]) -> dict[str, float] | None:
        preds = np.asarray(jax.device_get(_predict(eval_params)), dtype=np.float64)[:n_valid]
        return compute_distance_accuracy_metrics(
            eval_set.distances,
            preds,
            bucket_edges=eval_set.bucket_edges,
        )

    return _evaluate


def run_training_eval(
    *,
    step: int,
    eval_options,
    output_dir: Path,
    train_options: DistTrainOptions,
    search_model,
    search_model_name: str,
    eval_puzzle: Puzzle,
    eval_puzzle_name: str,
    eval_puzzle_opts: PuzzleOptions,
    eval_kwargs: dict,
    logger,
    pbar,
    **kwargs,
):
    run_label, search_builder_fn, eval_builder_kwargs = resolve_eval_search_entry(
        train_options=train_options, search_model_name=search_model_name
    )
    with pbar.pause():
        run_evaluation_sweep(
            puzzle=eval_puzzle,
            puzzle_name=eval_puzzle_name,
            search_model=search_model,
            search_model_name=search_model_name,
            run_label=run_label,
            search_builder_fn=search_builder_fn,
            eval_options=eval_options,
            puzzle_opts=eval_puzzle_opts,
            output_dir=output_dir,
            logger=logger,
            step=step,
            **eval_builder_kwargs,
            **eval_kwargs,
            **kwargs,
        )


def finalize_training(
    *,
    state: TrainStateExtended,
    save_prefix: str,
    steps: int,
    eval_options,
    train_options: DistTrainOptions,
    search_model,
    search_model_name: str,
    eval_puzzle: Puzzle,
    eval_puzzle_name: str,
    eval_puzzle_opts: PuzzleOptions,
    eval_kwargs: dict,
    logger,
    pbar,
    **kwargs,
):
    """Save the final checkpoint, run the closing evaluation sweep and close the logger."""
    search_model.params = state.get_full_eval_params()
    backup_path = os.path.join(logger.log_dir, f"{save_prefix}_final.pkl")
    search_model.save_model(path=backup_path)
    print(f"Saved final checkpoint to: {backup_path}")
    logger.log_artifact(backup_path, f"{save_prefix}_final", "model")

    if train_options.eval_count > 0 and eval_options.num_eval > 0:
        run_training_eval(
            step=steps,
            eval_options=eval_options,
            output_dir=Path(logger.log_dir) / "evaluation",
            train_options=train_options,
            search_model=search_model,
            search_model_name=search_model_name,
            eval_puzzle=eval_puzzle,
            eval_puzzle_name=eval_puzzle_name,
            eval_puzzle_opts=eval_puzzle_opts,
            eval_kwargs=eval_kwargs,
            logger=logger,
            pbar=pbar,
            **kwargs,
        )

    logger.close()
