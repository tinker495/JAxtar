"""Tyro benchmark commands for exact datasets and generated workloads."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Annotated

import tyro
from rich.console import Console
from rich.markup import escape

from config.algorithm_registry import SEARCH_ALGORITHM_CATALOG, SearchAlgorithmEntry
from helpers.capture import tee_console
from helpers.config_printer import print_config
from helpers.eval_accuracy import ModelAccuracyEvaluator
from helpers.eval_reporter import EvalReporter, compare_eval_units
from neural_util.neural_distance_base import NeuralDistanceBase

from .config_utils import enrich_config
from .evaluation_runner import (
    SearchSweepEvaluator,
    build_eval_config_payload,
    build_stage0_eval_set,
)
from .options import (
    HeuristicBenchmarkArgs,
    QFunctionBenchmarkArgs,
    resolve_benchmark,
    resolve_eval,
    resolve_search_model,
)
from .runtime import run_cli

benchmark_app = tyro.extras.SubcommandApp()


def _build_benchmark_command(entry: SearchAlgorithmEntry):
    schema = (
        HeuristicBenchmarkArgs if entry.component_kind == "heuristic" else QFunctionBenchmarkArgs
    )

    def run(options):
        kwargs = resolve_benchmark(asdict(options))
        kwargs = resolve_eval(kwargs, variant="beam" if entry.is_beam else "default")
        kwargs = resolve_search_model(kwargs, entry.component_kind, is_benchmark=True)

        puzzle = kwargs["puzzle"]
        puzzle_name = kwargs["puzzle_name"]
        puzzle_opts = kwargs["puzzle_opts"]
        eval_options = kwargs["eval_options"]
        search_model = kwargs[entry.component_kind]
        benchmark = kwargs.get("benchmark")
        benchmark_name = kwargs.get("benchmark_name")
        benchmark_args = kwargs.get("benchmark_args")
        k_max = int(kwargs.get("k_max", 50))

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base_name = eval_options.run_name or f"{puzzle_name}_{entry.python_id}_{timestamp}"
        output_dir = (
            Path(kwargs["output_dir"]) if kwargs.get("output_dir") else Path("runs") / base_name
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        console = Console()

        with tee_console(output_dir / "console.log"):
            evaluator = SearchSweepEvaluator(
                puzzle=puzzle,
                puzzle_name=puzzle_name,
                search_model=search_model,
                search_model_name=entry.component_kind,
                search_builder_fn=entry.builder_fn,
                eval_options=eval_options,
                puzzle_opts=puzzle_opts,
                node_metric_label=entry.node_metric_label,
                run_label=entry.python_id,
                uses_expansion_margin=entry.uses_expansion_margin,
                benchmark=benchmark,
                benchmark_name=benchmark_name,
                benchmark_cli_options=kwargs.get("benchmark_cli_options"),
                console=console,
            )

            config_title = f"{entry.python_id.replace('_', ' ').title()} Evaluation Configuration"
            preview_payload = build_eval_config_payload(
                puzzle_opts=puzzle_opts,
                search_model=search_model,
                search_model_name=entry.component_kind,
                run_label=entry.python_id,
                eval_options=eval_options,
                benchmark_name=benchmark_name,
                benchmark_args=benchmark_args,
            )
            print_config(config_title, enrich_config(preview_payload))

            # Stage 0 -> Stage 1 (once per sweep, strictly after to_inference in resolve_search_model)
            eval_set = build_stage0_eval_set(
                puzzle,
                benchmark=benchmark,
                benchmark_name=benchmark_name,
                benchmark_args=benchmark_args,
                k_max=k_max,
            )
            accuracy_report = (
                ModelAccuracyEvaluator(search_model, eval_set).evaluate()
                if eval_set is not None and isinstance(search_model, NeuralDistanceBase)
                else None
            )

            # Stage 2: pure search sweep
            search_report = evaluator.run()

            # Stage 3: unified 5-file Eval Unit (console.log written by tee_console above)
            config_payload = build_eval_config_payload(
                puzzle_opts=puzzle_opts,
                search_model=search_model,
                search_model_name=entry.component_kind,
                run_label=entry.python_id,
                eval_options=eval_options,
                benchmark_name=benchmark_name,
                benchmark_args=benchmark_args,
                benchmark_meta=evaluator.benchmark_meta,
            )
            EvalReporter().report_evaluation(
                output_dir=output_dir,
                config_payload=config_payload,
                accuracy_report=accuracy_report,
                search_report=search_report,
                step=0,
                console=console,
                title_prefix=f"{puzzle_name} | {entry.python_id}",
            )
            console.print(f"Evaluation artifacts saved in [bold]{escape(str(output_dir))}[/bold]")

    run.__annotations__ = {"options": schema}
    run.__name__ = entry.python_id
    run.__doc__ = entry.eval_description
    benchmark_app.command(name=entry.cli_subcommand)(run)


for _entry in SEARCH_ALGORITHM_CATALOG:
    _build_benchmark_command(_entry)


@benchmark_app.command(name="compare")
def benchmark_compare(
    run_dirs: tyro.conf.Positional[tuple[Path, ...]],
    output_dir: Annotated[
        Path | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Output directory for the 3-file Comparison Report."),
    ] = None,
) -> None:
    """Compare 2+ schema_version=3 Eval Unit directories."""
    console = Console()
    target_dir = (
        output_dir
        if output_dir is not None
        else Path("runs") / f"comparison_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    compare_eval_units(run_dirs, output_dir=target_dir, console=console)
    console.print(f"Comparison report saved in [bold]{escape(str(target_dir))}[/bold]")


def benchmark(args=None):
    return run_cli(
        benchmark_app.cli,
        args,
        prog="benchmark",
        description="Benchmark search strategies with exact or generated workloads.",
    )


__all__ = ["benchmark", "benchmark_app"]
