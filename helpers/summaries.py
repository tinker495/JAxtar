from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from rich.panel import Panel
from rich.table import Table

from helpers.formatting import human_format


def create_summary_panel(results: list[dict], metrics: Optional[Dict[str, Any]] = None) -> Panel:
    """Creates a rich Panel with a summary of evaluation results."""
    summary_table = Table(
        title="[bold cyan]Evaluation Summary[/bold cyan]",
        show_header=True,
        header_style="bold magenta",
    )
    summary_table.add_column("Metric", style="dim", width=30)
    summary_table.add_column("Value", justify="right")

    num_puzzles = len(results)
    solved_results = [r for r in results if r["solved"]]
    num_solved = len(solved_results)
    success_rate = (num_solved / num_puzzles) * 100 if num_puzzles > 0 else 0

    summary_table.add_row("Puzzles Attempted", str(num_puzzles))
    summary_table.add_row("Success Rate", f"{success_rate:.2f}% ({num_solved}/{num_puzzles})")

    solved_with_opt_ref = [
        r
        for r in solved_results
        if r.get("benchmark_optimal_path_cost") is not None and r.get("path_cost") is not None
    ]
    optimal_matches = [
        r
        for r in solved_with_opt_ref
        if abs(r["path_cost"] - r["benchmark_optimal_path_cost"]) < 1e-6
    ]
    if solved_with_opt_ref:
        denom = len(solved_with_opt_ref)
        optimal_rate = (len(optimal_matches) / denom) * 100 if denom > 0 else 0.0
        summary_table.add_row(
            "Optimal Rate",
            f"{optimal_rate:.2f}% ({len(optimal_matches)}/{denom})",
        )

    if metrics:
        mae = metrics.get("mae")
        rmse = metrics.get("rmse")
        bias = metrics.get("bias")
        overest = metrics.get("overestimation_rate")
        r_squared = metrics.get("r_squared")
        ccc = metrics.get("ccc")
        if mae is not None:
            summary_table.add_row("Heuristic MAE", f"{float(mae):.3f}")
        if rmse is not None:
            summary_table.add_row("Heuristic RMSE", f"{float(rmse):.3f}")
        if bias is not None:
            summary_table.add_row("Heuristic Bias", f"{float(bias):+.3f}")
        if overest is not None:
            summary_table.add_row("Overestimation Rate", f"{float(overest):.1%}")
        if r_squared is not None:
            summary_table.add_row("Heuristic R-squared (R²)", f"{float(r_squared):.3f}")
        if ccc is not None:
            summary_table.add_row("Heuristic CCC (ρc)", f"{float(ccc):.3f}")

    if solved_results:
        solved_times = [r["search_time_s"] for r in solved_results]
        solved_nodes = [r["nodes_generated"] for r in solved_results]
        solved_paths = [r["path_cost"] for r in solved_results]

        summary_table.add_row("Avg. Search Time (Solved)", f"{np.mean(solved_times):.3f} s")
        summary_table.add_row(
            "Avg. Generated Nodes (Solved)",
            human_format(np.mean(solved_nodes)),
        )
        summary_table.add_row("Avg. Path Cost", f"{np.mean(solved_paths):.2f}")

        optimal_costs = [r.get("benchmark_optimal_path_cost") for r in solved_with_opt_ref]
        optimal_costs = [c for c in optimal_costs if c is not None]
        if optimal_costs:
            mean_opt_cost = np.mean(optimal_costs)
            summary_table.add_row("Avg. Optimal Cost", f"{float(mean_opt_cost):.2f}")
            cost_gaps = [
                r["path_cost"] - r["benchmark_optimal_path_cost"] for r in solved_with_opt_ref
            ]
            if cost_gaps:
                mean_gap = np.mean(cost_gaps)
                summary_table.add_row("Avg. Cost Gap", f"{float(mean_gap):+.2f}")

        # Length statistics are redundant with cost metrics for unit-cost puzzles,
        # so they are omitted from the summary table.
    else:
        summary_table.add_row("Avg. Search Time (Solved)", "N/A")
        summary_table.add_row("Avg. Generated Nodes (Solved)", "N/A")
        summary_table.add_row("Avg. Path Cost", "N/A")

    return Panel(summary_table, border_style="green", expand=False)


def create_comparison_summary_panel(combined_df: pd.DataFrame) -> Panel:
    """Creates a rich Panel with a summary of comparison results."""
    summary_table = Table(
        title="[bold cyan]Evaluation Comparison Summary[/bold cyan]",
        show_header=True,
        header_style="bold magenta",
    )
    summary_table.add_column("Run (Config Differences)", style="dim", width=30)
    summary_table.add_column("Success Rate", justify="right")
    summary_table.add_column("Avg. Search Time (Solved)", justify="right")
    summary_table.add_column("Avg. Generated Nodes (Solved)", justify="right")
    summary_table.add_column("Avg. Path Cost", justify="right")
    summary_table.add_column("MAE", justify="right")
    summary_table.add_column("Bias", justify="right")
    summary_table.add_column("R²", justify="right")
    summary_table.add_column("CCC", justify="right")

    for label, group in combined_df.groupby("run_label"):
        num_puzzles = len(group)
        solved_group = group[group["solved"]]
        num_solved = len(solved_group)
        success_rate = (num_solved / num_puzzles) * 100 if num_puzzles > 0 else 0

        # Heuristic metrics are stored per-run, not per-row. We need to get them from the config.
        # This requires a bit of a workaround since the config isn't directly passed here.
        # We assume the comparison report generation step will add these to the dataframe.
        mae = (
            group["heuristic_metrics.mae"].iloc[0]
            if "heuristic_metrics.mae" in group.columns
            else None
        )
        bias = (
            group["heuristic_metrics.bias"].iloc[0]
            if "heuristic_metrics.bias" in group.columns
            else None
        )
        r_squared = (
            group["heuristic_metrics.r_squared"].iloc[0]
            if "heuristic_metrics.r_squared" in group.columns
            else None
        )
        ccc = (
            group["heuristic_metrics.ccc"].iloc[0]
            if "heuristic_metrics.ccc" in group.columns
            else None
        )

        mae_str = f"{mae:.3f}" if pd.notna(mae) else "N/A"
        bias_str = f"{bias:+.3f}" if pd.notna(bias) else "N/A"
        r_squared_str = f"{r_squared:.3f}" if pd.notna(r_squared) else "N/A"
        ccc_str = f"{ccc:.3f}" if pd.notna(ccc) else "N/A"

        if not solved_group.empty:
            avg_time_str = f"{solved_group['search_time_s'].mean():.3f} s"
            avg_nodes_str = human_format(solved_group["nodes_generated"].mean())
            avg_path_cost_str = f"{solved_group['path_cost'].mean():.2f}"
        else:
            avg_time_str = "N/A"
            avg_nodes_str = "N/A"
            avg_path_cost_str = "N/A"

        summary_table.add_row(
            str(label),
            f"{success_rate:.2f}% ({num_solved}/{num_puzzles})",
            avg_time_str,
            avg_nodes_str,
            avg_path_cost_str,
            mae_str,
            bias_str,
            r_squared_str,
            ccc_str,
        )
    return Panel(summary_table, border_style="green", expand=False)
