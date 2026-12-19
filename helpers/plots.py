"""Single-figure composite evaluation and comparison plotting (``eval_summary.png``)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import repeat
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from helpers.metrics import (  # noqa: E402
    AccuracyReport,
    LoadedEvalUnit,
    is_gpu_workload_batch_size,
    resolve_compare_node_metric_label,
)

_SINGLE_FIGSIZE: tuple[float, float] = (14.0, 5.5)
_SWEEP_FIGSIZE: tuple[float, float] = (16.0, 10.0)
_DEFAULT_DPI: int = 150
_MAX_SCATTER_POINTS: int = 5_000
_GRID_ALPHA: float = 0.3
_PALETTE_BASE: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


def _palette_for_labels(labels: Sequence[str]) -> dict[str, Any]:
    unique = list(dict.fromkeys(labels))
    if len(unique) <= len(_PALETTE_BASE):
        return {label: _PALETTE_BASE[idx] for idx, label in enumerate(unique)}
    cmap = plt.get_cmap("turbo", len(unique))
    return {label: cmap(idx) for idx, label in enumerate(unique)}


def _format_expansion_margin(val: Any) -> str:
    if val is None or pd.isna(val):
        return "inf"
    fval = float(val)
    return "inf" if math.isinf(fval) else f"{fval:g}"


def _draw_placeholder(ax: plt.Axes, title: str, message: str) -> None:
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def _stratified_sample_indices(yt: np.ndarray, max_points: int) -> np.ndarray:
    """Select up to ``max_points`` indices stratified across 20 distance bins."""
    total = int(yt.size)
    if total <= max_points:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(0)
    edges = np.linspace(float(yt.min()), float(yt.max()), 21)
    strata = np.clip(np.digitize(yt, edges[1:-1], right=True), 0, 19)
    non_empty = [np.flatnonzero(strata == b) for b in range(20)]
    non_empty = [arr for arr in non_empty if arr.size > 0]

    raw_quotas = [
        max(1, min(int(arr.size), round(max_points * arr.size / total))) for arr in non_empty
    ]
    excess = sum(raw_quotas) - max_points
    while excess > 0:
        # Trim 1 point at a time from the largest stratum quotas (> 1) to preserve rare bins.
        largest = max(range(len(raw_quotas)), key=lambda idx: raw_quotas[idx])
        if raw_quotas[largest] <= 1:
            break
        raw_quotas[largest] -= 1
        excess -= 1

    picked: list[np.ndarray] = []
    for arr, quota in zip(non_empty, raw_quotas, strict=True):
        if arr.size <= quota:
            picked.append(arr)
        else:
            picked.append(rng.choice(arr, size=quota, replace=False))
    return np.concatenate(picked)


def _draw_accuracy_panels(
    ax_left: plt.Axes,
    ax_right: plt.Axes,
    accuracy_report: AccuracyReport | None,
) -> None:
    if accuracy_report is None or accuracy_report.y_true.size == 0:
        _draw_placeholder(ax_left, "Predicted vs Actual", "No accuracy evaluation set available")
        _draw_placeholder(
            ax_right, "Error & Signed Bias by Distance", "No accuracy evaluation set available"
        )
        return

    y_true = np.asarray(accuracy_report.y_true, dtype=np.float64)
    y_pred = np.asarray(accuracy_report.y_pred, dtype=np.float64)
    valid = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0.0)
    if not np.any(valid):
        _draw_placeholder(ax_left, "Predicted vs Actual", "No finite accuracy predictions")
        _draw_placeholder(
            ax_right, "Error & Signed Bias by Distance", "No finite accuracy predictions"
        )
        return

    yt = y_true[valid]
    yp = y_pred[valid]
    source_tier = str(accuracy_report.eval_set_meta.get("source_tier", "benchmark_optimal"))
    x_label = (
        "Reference Distance (Upper Bound)"
        if source_tier == "trajectory_upper_bound"
        else "Optimal Distance"
    )

    rounded = np.round(yt, 3)
    unique_d = np.unique(rounded)
    if unique_d.size <= 40:
        grouped = [yp[rounded == d] for d in unique_d]
        widths = max(0.25, float(np.min(np.diff(unique_d))) * 0.55) if unique_d.size > 1 else 0.5
        ax_left.boxplot(
            grouped,
            positions=unique_d,
            widths=widths,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "#4c72b0", "alpha": 0.45, "edgecolor": "#2a4365"},
            medianprops={"color": "#d62728", "linewidth": 1.5},
        )
        # Keep tick labels legible when there are up to 40 integer steps.
        if unique_d.size > 12:
            step = max(1, int(math.ceil(unique_d.size / 12)))
            tick_pos = unique_d[::step]
            ax_left.set_xticks(tick_pos)
            ax_left.set_xticklabels([f"{v:g}" for v in tick_pos])
        else:
            ax_left.set_xticks(unique_d)
            ax_left.set_xticklabels([f"{v:g}" for v in unique_d])
    else:
        idx = _stratified_sample_indices(yt, _MAX_SCATTER_POINTS)
        yt_plot, yp_plot = yt[idx], yp[idx]
        ax_left.scatter(yt_plot, yp_plot, s=6, alpha=0.35, color="#1f77b4", edgecolors="none")

    x_min, x_max = float(yt.min()), float(yt.max())
    ax_left.plot([x_min, x_max], [x_min, x_max], "k--", linewidth=1.2, label="y = x")
    y_low = min(0.0, float(yp.min()) * 1.05)
    y_high = max(x_max, float(np.quantile(yp, 0.995))) * 1.05
    if y_high <= y_low:
        y_high = y_low + 1.0
    ax_left.set_ylim(y_low, y_high)
    ax_left.set_xlabel(x_label)
    ax_left.set_ylabel(f"Predicted {accuracy_report.estimator_label}")
    ax_left.grid(True, alpha=_GRID_ALPHA)

    m = accuracy_report.metrics
    line1 = [
        f"MAE={m.get('mae', float('nan')):.2f}",
        f"Bias={m.get('bias', float('nan')):+.2f}",
        f"Over={m.get('overest_rate', 0.0) * 100:.1f}% (P95={m.get('overest_p95', 0.0):.2f})",
    ]
    line2 = [f"rho={m.get('spearman', 0.0):.2f}"]
    if "r_squared" in m:
        line2.append(f"R²={m['r_squared']:.3f}")
    if "ccc" in m:
        line2.append(f"CCC={m['ccc']:.3f}")
    if "consistency_violation" in m:
        line2.append(f"Cons={m['consistency_violation']:.2f}")
    if "q_action_regret" in m:
        line2.append(f"QReg={m['q_action_regret']:.2f}")
    ax_left.set_title(
        f"{accuracy_report.estimator_label} ({source_tier})\n"
        + " | ".join(line1)
        + "\n"
        + " | ".join(line2),
        fontsize=9.0,
    )
    ax_left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=True,
        fontsize=8.5,
    )

    # Right panel: single Y-axis MAE (±1 SD) + Signed Bias + y=0 (no twinx clutter).
    bins = accuracy_report.bins
    if not bins:
        _draw_placeholder(ax_right, "Error & Signed Bias by Distance", "No binned statistics")
        return

    dists = np.asarray([float(b["distance"]) for b in bins], dtype=np.float64)
    maes = np.asarray([float(b["mae"]) for b in bins], dtype=np.float64)
    stds = np.asarray([float(b["std"]) for b in bins], dtype=np.float64)
    biases = np.asarray([float(b["bias"]) for b in bins], dtype=np.float64)

    ax_right.plot(dists, maes, "-o", color="#1f77b4", markersize=4, label="MAE")
    ax_right.fill_between(
        dists,
        np.maximum(0.0, maes - stds),
        maes + stds,
        color="#1f77b4",
        alpha=0.18,
        label="MAE ± 1 SD",
    )
    ax_right.plot(dists, biases, "-s", color="#d62728", markersize=4, label="Signed Bias")
    ax_right.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_right.set_xlabel(x_label)
    ax_right.set_ylabel("Distance Error")
    ax_right.set_title("Error & Signed Bias by Distance", fontsize=10)
    ax_right.grid(True, alpha=_GRID_ALPHA)
    ax_right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        frameon=True,
        fontsize=8.5,
    )


def _draw_pareto_iqr(
    ax: plt.Axes,
    results_df: pd.DataFrame | None,
    summary_df: pd.DataFrame | None,
    *,
    group_col: str,
    node_metric_label: str,
    use_cost_gap: bool,
    palette: dict[str, Any],
) -> None:
    y_col = "cost_gap" if use_cost_gap else "path_cost"
    y_label = "Cost Gap (Path - Optimal)" if use_cost_gap else "Path Cost"

    if results_df is None or results_df.empty or summary_df is None or summary_df.empty:
        _draw_placeholder(ax, f"Pareto ({node_metric_label} vs {y_label})", "No search results")
        return

    plot_columns = results_df.columns.intersection([group_col, y_col, "nodes_generated"])
    solved = results_df.loc[results_df["solved"].astype(bool), plot_columns].copy()
    if solved.empty or y_col not in solved.columns:
        _draw_placeholder(
            ax, f"Pareto ({node_metric_label} vs {y_label})", "No solved samples to plot"
        )
        return

    solved[y_col] = pd.to_numeric(solved[y_col], errors="coerce")
    solved["nodes_generated"] = pd.to_numeric(solved["nodes_generated"], errors="coerce")
    solved = solved.dropna(subset=[y_col, "nodes_generated"])
    if solved.empty:
        _draw_placeholder(
            ax, f"Pareto ({node_metric_label} vs {y_label})", "No finite solved samples"
        )
        return

    plotted_any = False
    for label, group in solved.groupby(group_col, sort=False):
        label_str = str(label)
        x_vals = np.maximum(1.0, group["nodes_generated"].to_numpy(dtype=np.float64))
        y_vals = group[y_col].to_numpy(dtype=np.float64)
        x_q25, x_med, x_q75 = np.quantile(x_vals, [0.25, 0.5, 0.75])
        y_q25, y_med, y_q75 = np.quantile(y_vals, [0.25, 0.5, 0.75])
        xerr = [[max(0.0, x_med - x_q25)], [max(0.0, x_q75 - x_med)]]
        yerr = [[max(0.0, y_med - y_q25)], [max(0.0, y_q75 - y_med)]]
        color = palette.get(label_str, "#1f77b4")
        ax.errorbar(
            [x_med],
            [y_med],
            xerr=xerr,
            yerr=yerr,
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=3.5,
            markersize=6.5,
            label=label_str,
        )
        plotted_any = True

    if not plotted_any:
        _draw_placeholder(ax, f"Pareto ({node_metric_label} vs {y_label})", "No valid series")
        return

    ax.set_xscale("log")
    ax.set_xlabel(f"{node_metric_label} (median ± IQR, log scale)")
    ax.set_ylabel(f"{y_label} (median ± IQR)")
    ax.set_title(f"Search Pareto: {node_metric_label} vs {y_label}", fontsize=10)
    ax.grid(True, which="both", alpha=_GRID_ALPHA)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=min(3, max(1, len(palette))),
        frameon=True,
        fontsize=8,
    )


def _select_sweep_axes(summary_df: pd.DataFrame) -> tuple[str, str | None]:
    """Deterministic axis priority avoiding nunique()-tie axis flips."""
    em_vals = summary_df["expansion_margin"].map(_format_expansion_margin)
    cw_vals = summary_df["cost_weight"].map(lambda v: f"{float(v):g}")
    bs_vals = summary_df["batch_size"].map(lambda v: str(int(v)))

    n_em = int(em_vals.nunique())
    n_cw = int(cw_vals.nunique())
    n_bs = int(bs_vals.nunique())

    varying = int(n_em > 1) + int(n_cw > 1) + int(n_bs > 1)
    if varying >= 3:
        return "config_id", None
    if n_em > 1:
        if n_cw > 1:
            return "expansion_margin", "cost_weight"
        if n_bs > 1:
            return "expansion_margin", "batch_size"
        return "expansion_margin", None
    if n_cw > 1:
        if n_bs > 1:
            return "cost_weight", "batch_size"
        return "cost_weight", None
    if n_bs > 1:
        return "batch_size", None
    return "config_id", None


def _axis_display_value(col: str, val: Any) -> str:
    if col == "expansion_margin":
        return _format_expansion_margin(val)
    if col == "cost_weight":
        return f"{float(val):g}"
    if col == "batch_size":
        return str(int(val))
    return str(val)


def _draw_config_summary_bars(
    ax: plt.Axes,
    summary_df: pd.DataFrame | None,
    *,
    use_cost_gap: bool,
    x_col_override: str | None = None,
) -> None:
    y_col = "cost_gap" if use_cost_gap else "path_cost"
    y_label = "Mean Cost Gap" if use_cost_gap else "Mean Path Cost"

    if summary_df is None or summary_df.empty:
        _draw_placeholder(ax, f"Config Summary ({y_label})", "No summary rows")
        return

    if x_col_override is not None:
        x_col, hue_col = x_col_override, None
    else:
        x_col, hue_col = _select_sweep_axes(summary_df)

    x_labels = summary_df[x_col].map(lambda v: _axis_display_value(x_col, v))
    x_categories = list(dict.fromkeys(x_labels))
    x_positions = np.arange(len(x_categories), dtype=np.float64)

    if hue_col is not None:
        hue_labels = summary_df[hue_col].map(lambda v: _axis_display_value(hue_col, v))
        hue_categories = list(dict.fromkeys(hue_labels))
    else:
        hue_labels = repeat("", len(summary_df))
        hue_categories = [""]

    # Colliding display labels use the first matching row, even with a non-unique index.
    first_positions: dict[tuple[str, str], int] = {}
    for pos, labels in enumerate(zip(x_labels, hue_labels, strict=True)):
        first_positions.setdefault(labels, pos)

    palette = _palette_for_labels(hue_categories)
    num_hues = len(hue_categories)
    bar_width = 0.78 / max(1, num_hues)

    max_finite_y = 0.0
    if y_col in summary_df.columns:
        finite_y = pd.to_numeric(summary_df[y_col], errors="coerce").dropna()
        if not finite_y.empty:
            max_finite_y = float(np.max(np.abs(finite_y.to_numpy(dtype=np.float64))))
    placeholder_height = (max_finite_y * 0.04) if max_finite_y > 0.0 else 0.05
    y_scale = max(max_finite_y, placeholder_height)
    label_offset = y_scale * 0.03
    max_bar_top = 0.0

    for h_idx, hue_val in enumerate(hue_categories):
        offset = (h_idx - (num_hues - 1) / 2.0) * bar_width
        color = palette[hue_val] if hue_col is not None else "#1f77b4"
        legend_label = f"{hue_col}={hue_val}" if hue_col is not None else None
        labeled = False
        for x_idx, x_val in enumerate(x_categories):
            pos = first_positions.get((x_val, hue_val))
            if pos is None:
                continue
            row = summary_df.iloc[pos]
            rate = float(row.get("success_rate", 0.0))
            raw_y = row.get(y_col)
            y_val = float(raw_y) if raw_y is not None and pd.notna(raw_y) else float("nan")
            bar_x = x_positions[x_idx] + offset
            if math.isfinite(y_val):
                ax.bar(
                    bar_x,
                    y_val,
                    width=bar_width * 0.92,
                    color=color,
                    alpha=0.88,
                    edgecolor="#222222",
                    linewidth=0.6,
                    label=legend_label if not labeled else None,
                )
                labeled = True
                max_bar_top = max(max_bar_top, y_val)
                if rate < 1.0:
                    ax.text(
                        bar_x,
                        y_val + label_offset,
                        f"{rate:.0%}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        color="#333333",
                    )
            else:
                # Render a visible hatched placeholder so 0-solved configs never vanish.
                ax.bar(
                    bar_x,
                    placeholder_height,
                    width=bar_width * 0.92,
                    color="#eeeeee",
                    edgecolor=color if hue_col is not None else "#777777",
                    hatch="///",
                    linewidth=0.9,
                    label=legend_label if not labeled else None,
                )
                labeled = True
                max_bar_top = max(max_bar_top, placeholder_height)
                ax.text(
                    bar_x,
                    placeholder_height + label_offset,
                    f"{rate:.0%}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#b00020",
                )

    lo, hi = ax.get_ylim()
    ax.set_ylim(bottom=min(0.0, lo), top=max(hi, max_bar_top + label_offset * 6.0))

    ax.set_xticks(x_positions)
    rotation = 20 if len(x_categories) > 4 or x_col in ("config_id", "run_id") else 0
    ax.set_xticklabels(x_categories, rotation=rotation, ha="right" if rotation else "center")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_label)
    ax.set_title(f"Config Summary: {y_label} (labels show solve rate < 100%)", fontsize=10)
    ax.grid(True, axis="y", alpha=_GRID_ALPHA)
    if hue_col is not None:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=min(4, max(1, num_hues)),
            frameon=True,
            fontsize=8,
        )


def plot_eval_summary(
    *,
    accuracy_report: AccuracyReport | None,
    results_df: pd.DataFrame | None,
    summary_df: pd.DataFrame | None,
    node_metric_label: str = "Nodes Generated",
    title_prefix: str = "",
) -> plt.Figure:
    """Render a single composite ``eval_summary.png`` (``1x2`` single or ``2x2`` sweep)."""
    num_configs = int(len(summary_df)) if summary_df is not None else 0
    is_sweep = num_configs > 1
    use_cost_gap = bool(
        summary_df is not None
        and "cost_gap" in summary_df.columns
        and summary_df["cost_gap"].notna().any()
    )

    if not is_sweep:
        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=_SINGLE_FIGSIZE, dpi=_DEFAULT_DPI)
        _draw_accuracy_panels(ax_left, ax_right, accuracy_report)
    elif accuracy_report is None:
        fig, (ax_bl, ax_br) = plt.subplots(1, 2, figsize=_SINGLE_FIGSIZE, dpi=_DEFAULT_DPI)
        config_ids = summary_df["config_id"].astype(str).tolist() if summary_df is not None else []
        palette = _palette_for_labels(config_ids)
        _draw_pareto_iqr(
            ax_bl,
            results_df,
            summary_df,
            group_col="config_id",
            node_metric_label=node_metric_label,
            use_cost_gap=use_cost_gap,
            palette=palette,
        )
        _draw_config_summary_bars(ax_br, summary_df, use_cost_gap=use_cost_gap)
    else:
        fig, axes = plt.subplots(2, 2, figsize=_SWEEP_FIGSIZE, dpi=_DEFAULT_DPI)
        _draw_accuracy_panels(axes[0, 0], axes[0, 1], accuracy_report)
        config_ids = summary_df["config_id"].astype(str).tolist() if summary_df is not None else []
        palette = _palette_for_labels(config_ids)
        _draw_pareto_iqr(
            axes[1, 0],
            results_df,
            summary_df,
            group_col="config_id",
            node_metric_label=node_metric_label,
            use_cost_gap=use_cost_gap,
            palette=palette,
        )
        _draw_config_summary_bars(axes[1, 1], summary_df, use_cost_gap=use_cost_gap)

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=11.5, fontweight="bold")
    top = 0.94 if title_prefix else 1.0
    if is_sweep and accuracy_report is not None:
        fig.tight_layout(rect=(0.0, 0.06, 1.0, top), h_pad=2.8)
    else:
        fig.tight_layout(rect=(0.0, 0.12, 1.0, top))
    return fig


def _select_representative_rows(
    loaded_units: Sequence[LoadedEvalUnit],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract one representative configuration's summary and results per ``run_id``."""
    rep_summaries: list[pd.DataFrame] = []
    rep_results: list[pd.DataFrame] = []

    for unit in loaded_units:
        sdf = unit.summary_df
        if sdf.empty:
            continue
        candidates = sdf
        if "gpu_workload_eligible" in sdf.columns:
            gpu_rows = sdf[sdf["gpu_workload_eligible"].astype(bool)]
            if not gpu_rows.empty:
                candidates = gpu_rows
        elif "batch_size" in sdf.columns:
            gpu_rows = sdf[sdf["batch_size"].map(is_gpu_workload_batch_size)]
            if not gpu_rows.empty:
                candidates = gpu_rows
        if (
            "is_representative" in candidates.columns
            and candidates["is_representative"].astype(bool).any()
        ):
            rep_row = candidates[candidates["is_representative"].astype(bool)].iloc[[0]].copy()
        else:
            rep_row = candidates.iloc[[0]].copy()
        rep_config_id = str(rep_row["config_id"].iloc[0])
        rep_row.insert(0, "run_id", unit.run_id)
        rep_summaries.append(rep_row)

        rdf = unit.results_df
        if not rdf.empty and "config_id" in rdf.columns:
            sub = rdf[rdf["config_id"].astype(str) == rep_config_id].copy()
            if not sub.empty:
                sub["run_id"] = unit.run_id
                rep_results.append(sub)

    rep_summary_df = (
        pd.concat(rep_summaries, ignore_index=True) if rep_summaries else pd.DataFrame()
    )
    rep_results_df = pd.concat(rep_results, ignore_index=True) if rep_results else pd.DataFrame()
    return rep_summary_df, rep_results_df


def _compatible_accuracy_units(loaded_units: Sequence[LoadedEvalUnit]) -> tuple[bool, str]:
    puzzle_keys: set[str] = set()
    source_tiers: set[str] = set()
    for unit in loaded_units:
        acc = unit.config.get("accuracy")
        if not isinstance(acc, dict) or not acc.get("bins"):
            return False, "Accuracy curve overlay omitted: one or more runs lack accuracy bins."
        meta = acc.get("eval_set_meta") or {}
        pkey = meta.get("puzzle_key")
        if not pkey:
            return False, "Accuracy curve overlay omitted: missing puzzle_key."
        puzzle_keys.add(str(pkey))
        source_tiers.add(str(meta.get("source_tier", "")))
    if len(puzzle_keys) != 1:
        return (
            False,
            "Accuracy curve overlay omitted: runs evaluate different puzzle_key distributions.",
        )
    tier = next(iter(source_tiers), "benchmark_optimal")
    return True, tier


def plot_compare_summary(
    *,
    loaded_units: Sequence[LoadedEvalUnit],
) -> plt.Figure:
    """Render offline multi-run comparison summary (``2x2`` if curves compatible else ``1x2``)."""
    run_ids = [u.run_id for u in loaded_units]
    palette = _palette_for_labels(run_ids)
    rep_summary_df, rep_results_df = _select_representative_rows(loaded_units)

    node_metric_label = resolve_compare_node_metric_label(loaded_units)
    use_cost_gap = bool(
        not rep_summary_df.empty
        and "cost_gap" in rep_summary_df.columns
        and rep_summary_df["cost_gap"].notna().any()
    )

    curves_compatible, tier_or_notice = _compatible_accuracy_units(loaded_units)
    if curves_compatible:
        fig, axes = plt.subplots(2, 2, figsize=_SWEEP_FIGSIZE, dpi=_DEFAULT_DPI)
        ax_mae, ax_bias = axes[0, 0], axes[0, 1]
        ax_pareto, ax_bars = axes[1, 0], axes[1, 1]
        x_label = (
            "Reference Distance (Upper Bound)"
            if tier_or_notice == "trajectory_upper_bound"
            else "Optimal Distance"
        )
        for unit in loaded_units:
            acc = unit.config["accuracy"]
            bins = acc["bins"]
            dists = np.asarray([float(b["distance"]) for b in bins], dtype=np.float64)
            maes = np.asarray([float(b["mae"]) for b in bins], dtype=np.float64)
            biases = np.asarray([float(b["bias"]) for b in bins], dtype=np.float64)
            color = palette[unit.run_id]
            ax_mae.plot(dists, maes, "-o", markersize=3.5, color=color, label=unit.run_id)
            ax_bias.plot(dists, biases, "-s", markersize=3.5, color=color, label=unit.run_id)

        legend_cols = min(3, max(1, len(loaded_units)))
        ax_mae.set_xlabel(x_label)
        ax_mae.set_ylabel("MAE")
        ax_mae.set_title(f"Distance-Binned MAE ({tier_or_notice})", fontsize=10)
        ax_mae.grid(True, alpha=_GRID_ALPHA)
        ax_mae.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=legend_cols,
            frameon=True,
            fontsize=8,
        )

        ax_bias.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7)
        ax_bias.set_xlabel(x_label)
        ax_bias.set_ylabel("Signed Bias")
        ax_bias.set_title(f"Distance-Binned Signed Bias ({tier_or_notice})", fontsize=10)
        ax_bias.grid(True, alpha=_GRID_ALPHA)
        ax_bias.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=legend_cols,
            frameon=True,
            fontsize=8,
        )

        fig.suptitle(
            "Offline Evaluation Comparison (Representative Configs)",
            fontsize=11.5,
            fontweight="bold",
        )
    else:
        fig, (ax_pareto, ax_bars) = plt.subplots(1, 2, figsize=_SINGLE_FIGSIZE, dpi=_DEFAULT_DPI)
        fig.suptitle(
            f"Offline Evaluation Comparison — {tier_or_notice}",
            fontsize=10.5,
            fontweight="bold",
        )

    _draw_pareto_iqr(
        ax_pareto,
        rep_results_df,
        rep_summary_df,
        group_col="run_id",
        node_metric_label=node_metric_label,
        use_cost_gap=use_cost_gap,
        palette=palette,
    )
    _draw_config_summary_bars(
        ax_bars,
        rep_summary_df,
        use_cost_gap=use_cost_gap,
        x_col_override="run_id",
    )
    if curves_compatible:
        fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.94), h_pad=2.8)
    else:
        fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.92))
    return fig


__all__ = ["plot_eval_summary", "plot_compare_summary"]
