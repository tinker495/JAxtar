from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .constants import (
    COLOR_NEUTRAL,
    COMPARISON_FIGSIZE,
    COMPARISON_SCATTER_MAX_POINTS,
    GRID_ALPHA,
    GRID_LINESTYLE,
    WIDE_FIGSIZE,
)
from .utils import _plot_scatter_with_ellipses


def _sorted_param_values(df: pd.DataFrame, col: str) -> list[str]:
    values = df[col].replace([np.inf, -np.inf], "inf").astype(str)
    df[col] = values
    unique_vals = list(values.unique())
    try:
        return sorted(unique_vals, key=lambda x: float(x) if x != "inf" else float("inf"))
    except (ValueError, TypeError):
        return sorted(unique_vals)


def _draw_grouped_boxplot(
    ax: plt.Axes,
    df: pd.DataFrame,
    *,
    y_metric: str,
    y_label: str,
    title: str,
    sorted_labels: list[str],
    varying_params: list[str],
    log_scale: bool = False,
) -> None:
    if len(varying_params) == 0 or len(varying_params) > 2:
        x_var = "run_label"
        sns.boxplot(data=df, x=x_var, y=y_metric, order=sorted_labels, ax=ax)
        ax.set_xlabel("Run")
    elif len(varying_params) == 1:
        x_var = varying_params[0]
        x_order = _sorted_param_values(df, x_var)
        sns.boxplot(data=df, x=x_var, y=y_metric, order=x_order, ax=ax)
        ax.set_xlabel(x_var)
    else:
        sorted_params = sorted(varying_params, key=lambda p: df[p].nunique(), reverse=True)
        p_x, p_hue = sorted_params[0], sorted_params[1]
        x_order = _sorted_param_values(df, p_x)
        hue_order = _sorted_param_values(df, p_hue)
        sns.boxplot(
            data=df,
            x=p_x,
            y=y_metric,
            hue=p_hue,
            order=x_order,
            hue_order=hue_order,
            ax=ax,
        )
        ax.set_xlabel(p_x)

    final_y_label = y_label
    if log_scale:
        positive_vals = df[y_metric].dropna()
        if not positive_vals.empty and (positive_vals > 0).any():
            ax.set_yscale("log")
            final_y_label += " (log scale)"

    ax.set_title(title)
    ax.set_ylabel(final_y_label)
    ax.grid(True, axis="y", linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)


def _plot_path_cost_comparison(
    plot_df: pd.DataFrame,
    sorted_labels: list[str],
    varying_params: list[str],
) -> plt.Figure:
    has_opt_cost = (
        "benchmark_optimal_path_cost" in plot_df.columns
        and plot_df["benchmark_optimal_path_cost"].notna().any()
    )

    if not has_opt_cost:
        fig, ax = plt.subplots(figsize=COMPARISON_FIGSIZE)
        _draw_grouped_boxplot(
            ax,
            plot_df.copy(),
            y_metric="path_cost",
            y_label="Path Cost",
            title="Path Cost Comparison",
            sorted_labels=sorted_labels,
            varying_params=varying_params,
            log_scale=False,
        )
        fig.tight_layout()
        return fig

    gap_df = plot_df.dropna(subset=["path_cost", "benchmark_optimal_path_cost"]).copy()
    gap_df["cost_gap"] = gap_df["path_cost"] - gap_df["benchmark_optimal_path_cost"]
    mean_optimal = float(gap_df["benchmark_optimal_path_cost"].mean())

    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIGSIZE)
    ax_cost, ax_gap = axes

    _draw_grouped_boxplot(
        ax_cost,
        plot_df.copy(),
        y_metric="path_cost",
        y_label="Path Cost",
        title=f"Path Cost Distribution (Mean Optimal={mean_optimal:.2f})",
        sorted_labels=sorted_labels,
        varying_params=varying_params,
        log_scale=False,
    )
    ax_cost.axhline(
        mean_optimal,
        color=COLOR_NEUTRAL,
        linestyle="--",
        linewidth=1.2,
        label=f"Mean Optimal ({mean_optimal:.2f})",
    )
    ax_cost.legend(loc="best", fontsize=9)

    _draw_grouped_boxplot(
        ax_gap,
        gap_df,
        y_metric="cost_gap",
        y_label="Cost Gap (Path - Optimal)",
        title="Cost Gap vs. Benchmark Optimal",
        sorted_labels=sorted_labels,
        varying_params=varying_params,
        log_scale=False,
    )
    ax_gap.axhline(0.0, color=COLOR_NEUTRAL, linestyle="--", linewidth=1.2)

    opt_summary_parts = []
    for label in sorted_labels:
        grp = gap_df[gap_df["run_label"] == label]
        if grp.empty:
            continue
        opt_rate = float((np.abs(grp["cost_gap"]) < 1e-6).mean()) * 100.0
        mean_gap = float(grp["cost_gap"].mean())
        opt_summary_parts.append(f"{label}: opt={opt_rate:.0f}%, gap={mean_gap:+.2f}")
    if opt_summary_parts:
        summary_text = "\n".join(opt_summary_parts[:6])
        if len(opt_summary_parts) > 6:
            summary_text += f"\n... (+{len(opt_summary_parts) - 6} more)"
        ax_gap.text(
            0.98,
            0.98,
            summary_text,
            transform=ax_gap.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
        )

    fig.suptitle("Path Cost & Benchmark Optimality Comparison", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _plot_search_efficiency(
    plot_df: pd.DataFrame,
    sorted_labels: list[str],
    varying_params: list[str],
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIGSIZE)
    ax_nodes, ax_time = axes

    _draw_grouped_boxplot(
        ax_nodes,
        plot_df.copy(),
        y_metric="nodes_generated",
        y_label="Nodes Generated",
        title="Generated Nodes",
        sorted_labels=sorted_labels,
        varying_params=varying_params,
        log_scale=True,
    )
    _draw_grouped_boxplot(
        ax_time,
        plot_df.copy(),
        y_metric="search_time_s",
        y_label="Search Time (s)",
        title="Search Time",
        sorted_labels=sorted_labels,
        varying_params=varying_params,
        log_scale=True,
    )

    fig.suptitle("Search Efficiency Comparison", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_comparison_analysis(
    solved_df: pd.DataFrame,
    sorted_labels: list[str],
    scatter_max_points: int = COMPARISON_SCATTER_MAX_POINTS,
    varying_params: Optional[List[str]] = None,
) -> dict[str, plt.Figure]:
    """Generate the 3 core search comparison figures for single runs and sweeps."""
    if solved_df.empty:
        return {}

    plot_df = solved_df.copy()
    resolved_varying = [p for p in (varying_params or []) if p in plot_df.columns]

    return {
        "nodes_vs_path_cost": _plot_scatter_with_ellipses(
            solved_df=plot_df,
            x_col="nodes_generated",
            y_col="path_cost",
            hue_col="run_label",
            sorted_labels=sorted_labels,
            scatter_max_points=scatter_max_points,
            legend_title="Run (Config Differences)",
            title="Generated Nodes vs. Path Cost by Run",
            x_log=True,
            y_log=False,
            add_annotations=False,
            varying_params=resolved_varying,
        ),
        "path_cost_comparison": _plot_path_cost_comparison(
            plot_df,
            sorted_labels,
            resolved_varying,
        ),
        "search_efficiency": _plot_search_efficiency(
            plot_df,
            sorted_labels,
            resolved_varying,
        ),
    }
