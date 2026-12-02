import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from helpers.logger import BaseLogger
from helpers.plots import (
    plot_comparison_analysis,
    plot_error_by_distance,
    plot_heuristic_accuracy,
)
from helpers.summaries import create_comparison_summary_panel
from helpers.util import display_value, flatten_dict, make_hashable

_SUMMARY_HEURISTIC_COLS: tuple[str, ...] = (
    "heuristic_metrics.mae",
    "heuristic_metrics.bias",
    "heuristic_metrics.r_squared",
    "heuristic_metrics.ccc",
)


@dataclass(frozen=True)
class AccuracyReportInput:
    """Representative accuracy payload rendered once per Comparison report."""

    results: list[dict]
    metrics: dict[str, Any]
    source_tier: Optional[str] = None


class ComparisonGenerator:
    def __init__(
        self,
        run_dirs: List[str],
        output_dir: Path,
        scatter_max_points: int,
        logger: Optional[BaseLogger] = None,
        step: int = 0,
        accuracy_report: Optional[AccuracyReportInput] = None,
    ):
        self.run_dirs = run_dirs
        self.output_dir = output_dir
        self.scatter_max_points = scatter_max_points
        self.logger = logger
        self.step = step
        self.accuracy_report = accuracy_report
        self.console = Console()

    def _save_and_log_figure(self, plot_name: str, fig: plt.Figure) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.output_dir / f"{plot_name}.png")
        if self.logger:
            self.logger.log_figure(f"Comparison/{plot_name}", fig, self.step)
        plt.close(fig)

    def generate_report(self):
        all_dfs = []
        all_configs = {}
        run_labels = {}

        for run_dir_str in self.run_dirs:
            run_dir = Path(run_dir_str)
            run_name = run_dir.name

            results_path = run_dir / "results.csv"
            if not results_path.exists():
                self.console.print(
                    f"[yellow]Warning: Cannot find results.csv in {run_dir_str}. Skipping.[/yellow]"
                )
                continue

            config_path = run_dir / "config.json"
            if not config_path.exists():
                self.console.print(
                    f"[yellow]Warning: Cannot find config.json in {run_dir_str}. Skipping.[/yellow]"
                )
                continue

            df = pd.read_csv(results_path)
            with open(config_path, "r") as f:
                config = json.load(f)

            df["run_label"] = run_name
            all_dfs.append(df)
            all_configs[run_name] = config

        if not all_dfs:
            self.console.print("[bold red]No valid evaluation runs found to compare.[/bold red]")
            return

        is_multi_run = len(all_dfs) > 1

        flat_configs = {name: flatten_dict(cfg) for name, cfg in all_configs.items()}
        config_df = pd.DataFrame.from_dict(flat_configs, orient="index")
        differing_params = []
        if is_multi_run and not config_df.empty:
            priority_params = [
                "eval_options.pop_ratio",
                "eval_options.cost_weight",
                "eval_options.batch_size",
            ]
            other_params = sorted(
                [
                    col
                    for col in config_df.columns
                    if col not in priority_params
                    and "metadata" not in col
                    and "puzzle_options" not in col
                    and "heuristic_metrics" not in col
                    and "benchmark_metrics" not in col
                    and "runtime_provenance" not in col
                ]
            )

            for col in priority_params + other_params:
                if col not in config_df.columns:
                    continue
                try:
                    if config_df[col].apply(make_hashable).nunique() > 1:
                        differing_params.append(col)
                except (ValueError, AttributeError, TypeError) as e:
                    self.console.print(f"Skipping column {col} due to error: {e}", style="dim red")

        if differing_params:
            for run_name, row in config_df.iterrows():
                diff_parts = []
                for param in differing_params:
                    val = row.get(param)
                    if val is not None:
                        param_name = param.split(".")[-1]
                        diff_parts.append(f"{param_name}={display_value(val)}")
                run_labels[run_name] = ", ".join(diff_parts)
        else:
            for run_name in config_df.index:
                run_labels[run_name] = run_name

        if is_multi_run:
            config_table = Table(
                title="[bold cyan]Configuration Differences[/bold cyan]",
                show_header=True,
                header_style="bold magenta",
            )
            config_table.add_column("Run Label", style="dim", width=30)
            for run_name in sorted(config_df.index, key=lambda x: run_labels[x]):
                config_table.add_column(run_labels[run_name], justify="right")

            for param in differing_params:
                values = [
                    display_value(config_df.loc[run_name, param])
                    for run_name in sorted(config_df.index, key=lambda x: run_labels[x])
                ]
                config_table.add_row(param, *values)

            if differing_params:
                self.console.print(Panel(config_table, border_style="yellow", expand=False))
            else:
                self.console.print(
                    "[bold yellow]No configuration differences found among runs.[/bold yellow]"
                )

        combined_df = pd.concat(all_dfs, ignore_index=True)

        available_heuristic_cols = [c for c in _SUMMARY_HEURISTIC_COLS if c in config_df.columns]
        if available_heuristic_cols:
            combined_df = combined_df.merge(
                config_df[available_heuristic_cols],
                left_on="run_label",
                right_index=True,
                how="left",
            )

        combined_df["run_label"] = combined_df["run_label"].map(run_labels)

        if is_multi_run:
            self.console.print(create_comparison_summary_panel(combined_df))
            self.console.print(f"Saving comparison plots to [bold]{self.output_dir}[/bold]")

        solved_df = combined_df[combined_df["solved"]].copy()
        if not solved_df.empty:
            sorted_labels = sorted(combined_df["run_label"].unique())

            expected_varying_cols = ["pop_ratio", "cost_weight", "batch_size"]
            varying_cols = [
                p.split(".")[-1] for p in differing_params if p.startswith("eval_options.")
            ]
            varying_cols = [c for c in varying_cols if c in expected_varying_cols]

            plots = plot_comparison_analysis(
                solved_df,
                sorted_labels,
                scatter_max_points=self.scatter_max_points,
                varying_params=varying_cols,
            )
            for plot_name, fig in plots.items():
                self._save_and_log_figure(plot_name, fig)

        if self.accuracy_report is not None:
            fig_acc = plot_heuristic_accuracy(
                self.accuracy_report.results,
                metrics=self.accuracy_report.metrics,
                source_tier=self.accuracy_report.source_tier,
            )
            self._save_and_log_figure("heuristic_accuracy", fig_acc)

            fig_err = plot_error_by_distance(
                self.accuracy_report.results,
                metrics=self.accuracy_report.metrics,
                source_tier=self.accuracy_report.source_tier,
            )
            self._save_and_log_figure("error_by_distance", fig_err)
