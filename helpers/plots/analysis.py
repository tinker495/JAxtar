from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from helpers.metrics import collect_accuracy_pairs, compute_distance_accuracy_metrics

from .constants import (
    COLOR_ERROR,
    COLOR_NEUTRAL,
    COLOR_PRIMARY,
    COLOR_WARNING,
    EXPANSION_COLORS,
    EXPANSION_SCATTER_MAX_POINTS,
    GRID_ALPHA,
    GRID_LINESTYLE,
    HEURISTIC_DIAGONAL_ALPHA,
    HEURISTIC_DIAGONAL_COLOR,
    HEURISTIC_DIAGONAL_LINESTYLE,
    LARGE_FIGSIZE,
    SCATTER_ALPHA_LOW,
    TALL_FIGSIZE,
    WIDE_FIGSIZE,
)


def plot_expansion_distribution(
    results: list[dict], scatter_max_points: int = EXPANSION_SCATTER_MAX_POINTS
) -> plt.Figure:
    """Plots the distribution of node costs, heuristics, and keys over expansion steps."""
    expansion_data = []
    for r in results:
        if r.get("expansion_analysis"):
            analysis = r["expansion_analysis"]
            # Filter only 1D arrays for DataFrame construction (states are 2D)
            flat_data = {
                k: v
                for k, v in analysis.items()
                if isinstance(v, (np.ndarray, list)) and np.ndim(v) == 1
            }
            df = pd.DataFrame(flat_data)
            df["seed"] = r["seed"]
            expansion_data.append(df)

    fig, axes = plt.subplots(3, 1, figsize=TALL_FIGSIZE, sharex=True)

    title = "Node Value Distribution over Expansion Steps"
    if len(results) == 1 and "seed" in results[0]:
        title += f" (Seed: {results[0]['seed']})"
    fig.suptitle(title, fontsize=16)

    if not expansion_data:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "No expansion data available.",
                ha="center",
                va="center",
                fontsize=12,
            )
        return fig

    combined_df = pd.concat(expansion_data, ignore_index=True)
    combined_df["key"] = combined_df["cost"] + combined_df["dist"]

    # Use a smaller sample for scatter plot if data is too large, to avoid overplotting
    sample_df = combined_df
    if len(combined_df) > scatter_max_points:
        sample_df = combined_df.sample(n=scatter_max_points, random_state=42)

    # Plot Cost (g) vs. Expansion Step
    sns.lineplot(
        data=combined_df,
        x="pop_generation",
        y="cost",
        ax=axes[0],
        color=EXPANSION_COLORS["cost"],
        label="Mean Cost",
        errorbar="sd",
    )
    sns.scatterplot(
        data=sample_df,
        x="pop_generation",
        y="cost",
        ax=axes[0],
        alpha=SCATTER_ALPHA_LOW,
        color=EXPANSION_COLORS["cost"],
        edgecolor=None,
        label="Expanded Nodes",
    )
    axes[0].set_title("Cost (g) Distribution")
    axes[0].set_ylabel("Cost")
    axes[0].legend()
    axes[0].grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA)

    # Plot Heuristic (h) vs. Expansion Step
    sns.lineplot(
        data=combined_df,
        x="pop_generation",
        y="dist",
        ax=axes[1],
        color=EXPANSION_COLORS["heuristic"],
        label="Mean Heuristic",
        errorbar="sd",
    )
    sns.scatterplot(
        data=sample_df,
        x="pop_generation",
        y="dist",
        ax=axes[1],
        alpha=SCATTER_ALPHA_LOW,
        color=EXPANSION_COLORS["heuristic"],
        edgecolor=None,
        label="Expanded Nodes",
    )
    axes[1].set_title("Heuristic (h) Distribution")
    axes[1].set_ylabel("Heuristic")
    axes[1].legend()
    axes[1].grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA)

    # Plot Key (f) vs. Expansion Step
    sns.lineplot(
        data=combined_df,
        x="pop_generation",
        y="key",
        ax=axes[2],
        color=EXPANSION_COLORS["key"],
        label="Mean Key (f=g+h)",
        errorbar="sd",
    )
    sns.scatterplot(
        data=sample_df,
        x="pop_generation",
        y="key",
        ax=axes[2],
        alpha=SCATTER_ALPHA_LOW,
        color=EXPANSION_COLORS["key"],
        edgecolor=None,
        label="Expanded Nodes",
    )
    axes[2].set_title("Key (f=g+h) Distribution")
    axes[2].set_xlabel("Expansion Step (Pop Generation)")
    axes[2].set_ylabel("Key Value")
    axes[2].legend()
    axes[2].grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def _format_source_label(source_tier: Optional[str], has_optimal: bool) -> str:
    if source_tier:
        return source_tier
    return "benchmark_optimal" if has_optimal else "search_path"


def plot_heuristic_accuracy(
    results: list[dict],
    metrics: Optional[Dict[str, Any]] = None,
    *,
    source_tier: Optional[str] = None,
) -> plt.Figure:
    """Plot actual vs. predicted distance distribution with unified accuracy annotations."""
    actual_arr, estimated_arr, has_optimal_in_results = collect_accuracy_pairs(results)
    has_optimal_path_used = (
        bool(metrics.get("has_optimal_path_used", has_optimal_in_results))
        if metrics
        else has_optimal_in_results
    )

    resolved_metrics: Optional[Dict[str, Any]] = metrics
    if actual_arr.size > 0 and (resolved_metrics is None or "mae" not in resolved_metrics):
        computed = compute_distance_accuracy_metrics(actual_arr, estimated_arr)
        if computed is not None:
            resolved_metrics = {**(resolved_metrics or {}), **computed}

    fig, ax = plt.subplots(figsize=LARGE_FIGSIZE)
    source_label = _format_source_label(source_tier, has_optimal_path_used)
    title = f"Heuristic/Q-function Accuracy ({source_label})"

    if resolved_metrics:
        stat_parts: list[str] = []
        if "mae" in resolved_metrics:
            stat_parts.append(f"MAE={float(resolved_metrics['mae']):.3f}")
        if "rmse" in resolved_metrics:
            stat_parts.append(f"RMSE={float(resolved_metrics['rmse']):.3f}")
        if "bias" in resolved_metrics:
            stat_parts.append(f"Bias={float(resolved_metrics['bias']):+.3f}")
        if "overestimation_rate" in resolved_metrics:
            stat_parts.append(f"Overest={float(resolved_metrics['overestimation_rate']):.1%}")
        if "r_squared" in resolved_metrics:
            stat_parts.append(f"$R^2$={float(resolved_metrics['r_squared']):.3f}")
        if "ccc" in resolved_metrics:
            stat_parts.append(f"$\\rho_c$={float(resolved_metrics['ccc']):.3f}")
        if stat_parts:
            title += "\n" + ", ".join(stat_parts)

    if actual_arr.size > 0:
        plot_df = pd.DataFrame(
            {
                "Actual Cost to Goal": actual_arr,
                "Estimated Distance": estimated_arr,
            }
        )
        unique_actual = np.unique(actual_arr)
        is_integer_like = bool(np.allclose(actual_arr, np.round(actual_arr), atol=1e-6))

        if is_integer_like and unique_actual.size <= 40:
            plot_df["Actual Cost to Goal"] = np.round(actual_arr).astype(int)
            sns.boxplot(data=plot_df, x="Actual Cost to Goal", y="Estimated Distance", ax=ax)
            sns.pointplot(
                data=plot_df,
                x="Actual Cost to Goal",
                y="Estimated Distance",
                estimator=np.median,
                color="red",
                linestyles="--",
                errorbar=None,
                ax=ax,
            )
            max_val = float(max(np.max(actual_arr), np.max(estimated_arr)))
            limit = int(np.ceil(max_val)) + 1 if max_val > 0 else 10
            sorted_x = sorted(plot_df["Actual Cost to Goal"].unique())
            diag_x = np.arange(len(sorted_x), dtype=float)
            diag_y = np.asarray(sorted_x, dtype=float)
            diag_label = (
                "y=x (Perfect Heuristic)"
                if has_optimal_path_used
                else "y=x (Perfect if found path is optimal)"
            )
            ax.plot(
                diag_x,
                diag_y,
                color=HEURISTIC_DIAGONAL_COLOR,
                linestyle=HEURISTIC_DIAGONAL_LINESTYLE,
                alpha=HEURISTIC_DIAGONAL_ALPHA,
                zorder=0,
                label=diag_label,
            )
            ax.set_ylim(0, limit)
            xticklabels = ax.get_xticklabels()
            if len(xticklabels) > 12:
                step = int(np.ceil(len(xticklabels) / 12))
                for idx, label in enumerate(xticklabels):
                    if idx % step != 0:
                        label.set_visible(False)
        else:
            ax.scatter(
                actual_arr,
                estimated_arr,
                alpha=0.35,
                s=18,
                color=COLOR_PRIMARY,
                edgecolor="none",
                label="Predictions",
            )
            max_val = float(max(np.max(actual_arr), np.max(estimated_arr)))
            limit = max_val * 1.05 if max_val > 0 else 10.0
            diag_label = (
                "y=x (Perfect Heuristic)"
                if has_optimal_path_used
                else "y=x (Perfect if found path is optimal)"
            )
            ax.plot(
                [0, limit],
                [0, limit],
                color=HEURISTIC_DIAGONAL_COLOR,
                linestyle=HEURISTIC_DIAGONAL_LINESTYLE,
                alpha=HEURISTIC_DIAGONAL_ALPHA,
                zorder=0,
                label=diag_label,
            )
            ax.set_xlim(0, limit)
            ax.set_ylim(0, limit)
    else:
        ax.text(
            0.5,
            0.5,
            "No data for heuristic accuracy plot.",
            ha="center",
            va="center",
            fontsize=12,
        )

    ax.set_title(title)
    ax.set_xlabel("Actual Cost to Goal")
    ax.set_ylabel("Estimated Distance (Heuristic/Q-Value)")
    handles, labels = ax.get_legend_handles_labels()
    valid_labels = [
        (handle, label)
        for handle, label in zip(handles, labels)
        if label and not label.startswith("_")
    ]
    if valid_labels:
        valid_handles, filtered_labels = zip(*valid_labels)
        ax.legend(valid_handles, filtered_labels)
    ax.grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA)
    fig.tight_layout()
    return fig


def plot_error_by_distance(
    results: list[dict],
    metrics: Optional[Dict[str, Any]] = None,
    *,
    bucket_edges: tuple[float, float] | None = None,
    source_tier: Optional[str] = None,
) -> plt.Figure:
    """Plot a 2-panel distance-stratified error diagnostic (MAE and signed bias/overestimation)."""
    actual_arr, estimated_arr, has_optimal_in_results = collect_accuracy_pairs(results)
    has_optimal_path_used = (
        bool(metrics.get("has_optimal_path_used", has_optimal_in_results))
        if metrics
        else has_optimal_in_results
    )
    source_label = _format_source_label(source_tier, has_optimal_path_used)

    fig, axes = plt.subplots(1, 2, figsize=WIDE_FIGSIZE)
    ax_mae, ax_bias = axes

    if actual_arr.size == 0:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "No data for distance error plot.",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
            )
        fig.suptitle(f"Error by Actual Distance ({source_label})", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        return fig

    resolved_metrics: Optional[Dict[str, Any]] = metrics
    if resolved_metrics is None or "bucket_q33" not in resolved_metrics:
        computed = compute_distance_accuracy_metrics(
            actual_arr,
            estimated_arr,
            bucket_edges=bucket_edges,
        )
        if computed is not None:
            resolved_metrics = {**(resolved_metrics or {}), **computed}

    if bucket_edges is not None:
        q33, q67 = float(bucket_edges[0]), float(bucket_edges[1])
    elif (
        resolved_metrics is not None
        and "bucket_q33" in resolved_metrics
        and "bucket_q67" in resolved_metrics
    ):
        q33 = float(resolved_metrics["bucket_q33"])
        q67 = float(resolved_metrics["bucket_q67"])
    else:
        q33_val, q67_val = np.quantile(actual_arr, [1.0 / 3.0, 2.0 / 3.0])
        q33, q67 = float(q33_val), float(q67_val)

    diff = estimated_arr - actual_arr
    df = pd.DataFrame(
        {
            "actual": actual_arr,
            "abs_err": np.abs(diff),
            "bias": diff,
            "overest": (diff > 0.0).astype(np.float64) * 100.0,
        }
    )

    unique_actual = np.unique(actual_arr)
    if unique_actual.size <= 40:
        df["dist_bin"] = (
            np.round(actual_arr)
            if np.allclose(actual_arr, np.round(actual_arr), atol=1e-6)
            else actual_arr
        )
    else:
        edges = np.linspace(float(actual_arr.min()), float(actual_arr.max()), 21)
        mids = 0.5 * (edges[:-1] + edges[1:])
        bin_ids = np.clip(np.digitize(actual_arr, edges) - 1, 0, len(mids) - 1)
        df["dist_bin"] = mids[bin_ids]

    grouped = (
        df.groupby("dist_bin", sort=True)
        .agg(
            mae=("abs_err", "mean"),
            mae_sd=("abs_err", "std"),
            bias=("bias", "mean"),
            overest_pct=("overest", "mean"),
            count=("actual", "size"),
        )
        .reset_index()
    )
    x_vals = grouped["dist_bin"].to_numpy(dtype=np.float64)
    mae_vals = grouped["mae"].to_numpy(dtype=np.float64)
    mae_sd = np.nan_to_num(grouped["mae_sd"].to_numpy(dtype=np.float64), nan=0.0)
    bias_vals = grouped["bias"].to_numpy(dtype=np.float64)
    overest_vals = grouped["overest_pct"].to_numpy(dtype=np.float64)

    # Left panel: MAE by actual distance with near/mid/far tertile lines
    ax_mae.plot(x_vals, mae_vals, marker="o", color=COLOR_PRIMARY, linewidth=2.0, label="MAE")
    if np.any(mae_sd > 0):
        ax_mae.fill_between(
            x_vals,
            np.maximum(0.0, mae_vals - mae_sd),
            mae_vals + mae_sd,
            color=COLOR_PRIMARY,
            alpha=0.18,
            label="±1 SD",
        )
    ax_mae.axvline(
        q33, color=COLOR_NEUTRAL, linestyle="--", linewidth=1.2, label=f"near/mid ({q33:.1f})"
    )
    ax_mae.axvline(
        q67, color=COLOR_ERROR, linestyle=":", linewidth=1.2, label=f"mid/far ({q67:.1f})"
    )

    bucket_summary = []
    if resolved_metrics:
        for bucket_name in ("near", "mid", "far"):
            key = f"{bucket_name}_mae"
            if key in resolved_metrics:
                bucket_summary.append(f"{bucket_name}={float(resolved_metrics[key]):.2f}")
    mae_title = "MAE by Actual Distance"
    if bucket_summary:
        mae_title += f" ({', '.join(bucket_summary)})"
    ax_mae.set_title(mae_title)
    ax_mae.set_xlabel("Actual Cost to Goal")
    ax_mae.set_ylabel("MAE (|pred - actual|)")
    ax_mae.set_ylim(bottom=0.0)
    ax_mae.grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA)
    ax_mae.legend(loc="best", fontsize=9)

    # Right panel: Signed bias (pred - actual) + overestimation rate (%)
    ax_bias.axhline(0.0, color=COLOR_NEUTRAL, linestyle="-", linewidth=1.0, alpha=0.8)
    line_bias = ax_bias.plot(
        x_vals,
        bias_vals,
        marker="o",
        color=COLOR_PRIMARY,
        linewidth=2.0,
        label="Bias (pred - actual)",
    )
    ax_bias.axvline(q33, color=COLOR_NEUTRAL, linestyle="--", linewidth=1.2)
    ax_bias.axvline(q67, color=COLOR_ERROR, linestyle=":", linewidth=1.2)
    ax_bias.set_xlabel("Actual Cost to Goal")
    ax_bias.set_ylabel("Signed Bias (pred - actual)", color=COLOR_PRIMARY)
    ax_bias.grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA)

    ax_over = ax_bias.twinx()
    line_over = ax_over.plot(
        x_vals,
        overest_vals,
        marker="s",
        linestyle="--",
        color=COLOR_WARNING,
        linewidth=1.6,
        alpha=0.85,
        label="Overestimation Rate (%)",
    )
    ax_over.set_ylabel("Overestimation Rate (%)", color=COLOR_WARNING)
    ax_over.set_ylim(0.0, 105.0)

    bias_title = "Signed Bias & Overestimation Rate"
    if (
        resolved_metrics
        and "bias" in resolved_metrics
        and "overestimation_rate" in resolved_metrics
    ):
        bias_title += (
            f" (Bias={float(resolved_metrics['bias']):+.2f}, "
            f"Overest={float(resolved_metrics['overestimation_rate']):.1%})"
        )
    ax_bias.set_title(bias_title)

    combined_lines = line_bias + line_over
    combined_labels = [str(line.get_label()) for line in combined_lines]
    ax_bias.legend(combined_lines, combined_labels, loc="best", fontsize=9)

    fig.suptitle(f"Error by Actual Distance ({source_label})", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig
