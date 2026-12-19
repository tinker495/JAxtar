"""Rich console summary panels aligned 1:1 with Eval CSVs and remote scalar metrics."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from helpers.formatting import human_format
from helpers.metrics import AccuracyReport


def _fmt_float(val: Any, fmt: str = ".3f", suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "N/A"
    fval = float(val)
    if not math.isfinite(fval):
        return "N/A"
    return f"{fval:{fmt}}{suffix}"


def _fmt_ratio_pct(val: Any) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    fval = float(val)
    if not math.isfinite(fval):
        return "N/A"
    return f"{fval * 100.0:.1f}%"


def _fmt_nodes(val: Any) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    fval = float(val)
    if not math.isfinite(fval):
        return "N/A"
    return human_format(fval)


def create_accuracy_panel(accuracy_report: AccuracyReport) -> Panel:
    """Create a compact Rich panel summarizing Stage 1 model accuracy metrics."""
    meta = accuracy_report.eval_set_meta
    table = Table(
        title=(
            f"[bold cyan]Model Accuracy ({accuracy_report.estimator_label} | "
            f"{meta.get('source_tier', 'unknown')}, "
            f"n={meta.get('num_states', len(accuracy_report.y_true))})[/bold cyan]"
        ),
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Metric", style="dim", no_wrap=True)
    table.add_column("Value", justify="right", no_wrap=True)

    metrics = accuracy_report.metrics
    table.add_row("MAE", _fmt_float(metrics.get("mae"), ".3f"))
    table.add_row("Bias", _fmt_float(metrics.get("bias"), "+.3f"))
    table.add_row("Overest Rate", _fmt_ratio_pct(metrics.get("overest_rate")))
    table.add_row("Overest P95", _fmt_float(metrics.get("overest_p95"), ".3f"))
    table.add_row("Spearman rho", _fmt_float(metrics.get("spearman"), ".3f"))
    table.add_row("R-squared (R²)", _fmt_float(metrics.get("r_squared"), ".3f"))
    table.add_row("CCC (ρc)", _fmt_float(metrics.get("ccc"), ".3f"))
    if "consistency_violation" in metrics:
        table.add_row("Consistency Viol.", _fmt_float(metrics["consistency_violation"], ".3f"))
    if "q_action_regret" in metrics:
        table.add_row("Q Action Regret", _fmt_float(metrics["q_action_regret"], ".3f"))
    return Panel(table, border_style="green", expand=False)


def create_search_summary_table(
    summary_df: pd.DataFrame,
    *,
    node_metric_label: str = "Nodes Generated",
    is_compare: bool = False,
) -> Panel:
    """Create a compact Rich panel aligned 1:1 with ``summary.csv`` and ``Eval/search/*``."""
    title = (
        "[bold cyan]Evaluation Comparison Summary[/bold cyan]"
        if is_compare
        else "[bold cyan]Search Sweep Summary[/bold cyan]"
    )
    has_opt = "optimal_rate" in summary_df.columns and summary_df["optimal_rate"].notna().any()
    has_gap = "cost_gap" in summary_df.columns and summary_df["cost_gap"].notna().any()
    has_acc = is_compare and "accuracy_mae" in summary_df.columns
    has_non_gpu = (
        "gpu_workload_eligible" in summary_df.columns
        and (~summary_df["gpu_workload_eligible"].fillna(True).astype(bool)).any()
    )
    compact = is_compare or has_gap

    table = Table(
        title=title,
        show_header=True,
        header_style="bold magenta",
        padding=(0, 0) if compact else (0, 1),
    )

    short_node_hdr = "Slots" if "Slot" in node_metric_label else "Nodes"
    time_hdr = "Time"
    if is_compare and "run_id" in summary_df.columns:
        table.add_column("Run", style="cyan", min_width=8, overflow="fold")
    table.add_column(
        "Config",
        style="dim",
        min_width=10 if is_compare else 16,
        no_wrap=not compact,
        overflow="fold",
    )
    if has_non_gpu:
        table.add_column("Scope", justify="center", no_wrap=True)
    table.add_column("Solve", justify="right", no_wrap=not is_compare)
    if has_opt:
        table.add_column("Opt", justify="right", no_wrap=True)
    table.add_column(short_node_hdr, justify="right", no_wrap=True)
    table.add_column(time_hdr, justify="right", no_wrap=True)
    table.add_column("Cost", justify="right", no_wrap=True)
    if has_gap:
        table.add_column("Gap", justify="right", no_wrap=True)
    if has_acc:
        table.add_column("MAE", justify="right", no_wrap=True)
        table.add_column("Bias", justify="right", no_wrap=True)

    for _, row in summary_df.iterrows():
        cells: list[str] = []
        if is_compare and "run_id" in summary_df.columns:
            cells.append(escape(str(row["run_id"])))
        cfg_label = escape(str(row["config_id"]))
        if bool(row.get("is_representative", False)) and not is_compare:
            cfg_label = f"* {cfg_label}"
        cells.append(cfg_label)
        if has_non_gpu:
            scope = str(
                row.get(
                    "workload_scope",
                    "gpu_workload" if bool(row.get("gpu_workload_eligible", True)) else "smoke",
                )
            )
            scope_cell = {
                "gpu_workload": "gpu",
                "below_gpu_floor": "[cyan]below_floor[/cyan]",
                "smoke": "[yellow]smoke[/yellow]",
            }.get(scope, "[yellow]smoke[/yellow]")
            cells.append(scope_cell)
        n_solved = int(row["n_solved"]) if pd.notna(row.get("n_solved")) else 0
        n_att = int(row["n_attempted"]) if pd.notna(row.get("n_attempted")) else 0
        cells.append(f"{_fmt_ratio_pct(row.get('success_rate'))} ({n_solved}/{n_att})")
        if has_opt:
            cells.append(_fmt_ratio_pct(row.get("optimal_rate")))
        cells.append(_fmt_nodes(row.get("nodes_median")))
        cells.append(_fmt_float(row.get("time_s_median"), ".2f", "s"))
        cells.append(_fmt_float(row.get("path_cost"), ".2f"))
        if has_gap:
            cells.append(_fmt_float(row.get("cost_gap"), "+.2f"))
        if has_acc:
            cells.append(_fmt_float(row.get("accuracy_mae"), ".3f"))
            cells.append(_fmt_float(row.get("accuracy_bias"), "+.3f"))
        table.add_row(*cells)

    subtitle = None
    if has_non_gpu:
        scopes_present = (
            set(summary_df["workload_scope"].astype(str))
            if "workload_scope" in summary_df.columns
            else {"smoke"}
        )
        parts: list[str] = []
        if "below_gpu_floor" in scopes_present:
            parts.append("below_floor: 129-1,023 (legacy/paper)")
        if "smoke" in scopes_present:
            parts.append("smoke: <=128")
        legend = "; ".join(parts) if parts else "batch_size < 1,024"
        subtitle = f"[dim]{legend} — excluded from GPU workload validation (>=1,024)[/dim]"
    return Panel(table, border_style="green", subtitle=subtitle, expand=False)
