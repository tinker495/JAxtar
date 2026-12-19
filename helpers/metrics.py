"""Single source of truth for JAxtar evaluation metrics, schemas, and report dataclasses."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

EVAL_UNIT_SCHEMA_VERSION: int = 3
GPU_WORKLOAD_MIN_BATCH_SIZE: int = 1024
GPU_WORKLOAD_STANDARD_BATCH_SIZES: tuple[int, ...] = (1024, 4096, 16384)
SMOKE_MAX_BATCH_SIZE: int = 128
WorkloadScope = Literal["gpu_workload", "below_gpu_floor", "smoke"]
OVERESTIMATION_EPS: float = 1e-3
OPTIMAL_COST_TOL: float = 1e-6
EDGE_DST_NONE: int = -1
EDGE_DST_GOAL: int = -2

ACCURACY_SCALAR_KEYS_HEURISTIC: tuple[str, ...] = (
    "mae",
    "bias",
    "overest_rate",
    "overest_p95",
    "spearman",
    "r_squared",
    "ccc",
    "consistency_violation",
)
ACCURACY_SCALAR_KEYS_QFUNCTION: tuple[str, ...] = (
    *ACCURACY_SCALAR_KEYS_HEURISTIC,
    "q_action_regret",
)
SEARCH_SCALAR_KEYS: tuple[str, ...] = (
    "success_rate",
    "nodes_median",
    "time_s_median",
    "path_cost",
)
BENCHMARK_SEARCH_SCALAR_KEYS: tuple[str, ...] = (
    *SEARCH_SCALAR_KEYS,
    "optimal_rate",
    "cost_gap",
)
SUMMARY_CSV_BASE_COLUMNS: tuple[str, ...] = (
    "config_id",
    "is_representative",
    "expansion_margin",
    "cost_weight",
    "batch_size",
    "workload_scope",
    "gpu_workload_eligible",
    "n_requested",
    "n_attempted",
    "n_solved",
    "early_stopped",
    "success_rate",
    "nodes_median",
    "nodes_mean",
    "time_s_median",
    "time_s_mean",
    "path_cost",
)
SUMMARY_CSV_BENCHMARK_COLUMNS: tuple[str, ...] = (
    "n_optimal",
    "optimal_rate",
    "cost_gap",
)
COMPARE_ACCURACY_COLUMNS: tuple[str, ...] = (
    "source_tier",
    "accuracy_mae",
    "accuracy_bias",
    "accuracy_overest_rate",
    "accuracy_overest_p95",
    "accuracy_spearman",
    "accuracy_r_squared",
    "accuracy_ccc",
    "accuracy_consistency_violation",
    "accuracy_q_action_regret",
)


def is_gpu_workload_batch_size(batch_size: int) -> bool:
    """Return whether ``batch_size`` meets the GPU container workload validation floor."""
    return int(batch_size) >= GPU_WORKLOAD_MIN_BATCH_SIZE


def classify_workload_scope(batch_size: int) -> WorkloadScope:
    """Classify ``batch_size`` into GPU workload, sub-1024 legacy/paper, or small smoke.

    Values ``>= 1,024`` qualify for GPU container workload validation. Values ``<= 128``
    (at or below ``MIN_EVAL_BATCH_SIZE``) are functional smokes, while ``129..1,023``
    (such as legacy 1,000-batch paper benchmarks) are labeled ``below_gpu_floor`` so they
    are excluded from GPU container aggregation without being mislabeled as smoke.
    """
    size = int(batch_size)
    if size >= GPU_WORKLOAD_MIN_BATCH_SIZE:
        return "gpu_workload"
    if size <= SMOKE_MAX_BATCH_SIZE:
        return "smoke"
    return "below_gpu_floor"


def format_config_id(expansion_margin: float, cost_weight: float, batch_size: int) -> str:
    """Build a canonical sweep configuration identifier using ``inf`` for infinite expansion_margin."""
    em_str = "inf" if math.isinf(expansion_margin) else f"{expansion_margin:g}"
    return f"em_{em_str}_cw_{cost_weight:g}_bs_{int(batch_size)}"


@dataclass(frozen=True)
class AccuracyReport:
    """Immutable Stage 1 accuracy evaluation output."""

    metrics: dict[str, float]
    y_true: np.ndarray
    y_pred: np.ndarray
    bins: list[dict[str, float | int]]
    model_role: Literal["heuristic", "qfunction"]
    estimator_label: str
    eval_set_meta: dict[str, Any]

    def to_config_dict(self) -> dict[str, Any]:
        """Serialize accuracy summary and curve bins for embedding in ``config.json``."""
        return {
            "model_role": self.model_role,
            "estimator_label": self.estimator_label,
            "eval_set_meta": dict(self.eval_set_meta),
            "metrics": {k: float(v) for k, v in self.metrics.items() if math.isfinite(float(v))},
            "bins": list(self.bins),
        }


@dataclass(frozen=True)
class SearchConfigSummary:
    """Single-configuration search sweep summary aligned across CSV, console, and remote loggers."""

    config_id: str
    is_representative: bool
    expansion_margin: float
    cost_weight: float
    batch_size: int
    workload_scope: WorkloadScope
    gpu_workload_eligible: bool
    n_requested: int
    n_attempted: int
    n_solved: int
    early_stopped: bool
    success_rate: float
    nodes_median: float
    nodes_mean: float
    time_s_median: float
    time_s_mean: float
    path_cost: float
    n_optimal: int | None = None
    optimal_rate: float | None = None
    cost_gap: float | None = None

    def to_row_dict(self, *, include_optimal: bool, include_cost_gap: bool) -> dict[str, Any]:
        row: dict[str, Any] = {
            "config_id": self.config_id,
            "is_representative": self.is_representative,
            "expansion_margin": self.expansion_margin,
            "cost_weight": self.cost_weight,
            "batch_size": self.batch_size,
            "workload_scope": self.workload_scope,
            "gpu_workload_eligible": self.gpu_workload_eligible,
            "n_requested": self.n_requested,
            "n_attempted": self.n_attempted,
            "n_solved": self.n_solved,
            "early_stopped": self.early_stopped,
            "success_rate": self.success_rate,
            "nodes_median": self.nodes_median,
            "nodes_mean": self.nodes_mean,
            "time_s_median": self.time_s_median,
            "time_s_mean": self.time_s_mean,
            "path_cost": self.path_cost,
        }
        if include_optimal:
            row["n_optimal"] = self.n_optimal
            row["optimal_rate"] = self.optimal_rate
        if include_cost_gap:
            row["cost_gap"] = self.cost_gap
        return row

    def to_remote_scalars(self) -> dict[str, float]:
        """Return finite representative ``Eval/search/*`` scalar values."""
        candidates: dict[str, float | None] = {
            "success_rate": self.success_rate,
            "nodes_median": self.nodes_median,
            "time_s_median": self.time_s_median,
            "path_cost": self.path_cost,
            "optimal_rate": self.optimal_rate,
            "cost_gap": self.cost_gap,
        }
        return {
            key: float(val)
            for key, val in candidates.items()
            if val is not None and math.isfinite(float(val))
        }


@dataclass(frozen=True)
class SearchSweepReport:
    """Immutable Stage 2 search sweep output consumed by Stage 3 reporting."""

    summary_df: pd.DataFrame
    results_df: pd.DataFrame
    representative_summary: SearchConfigSummary
    representative_config: dict[str, Any]
    configs: list[dict[str, Any]]
    node_metric_label: str
    has_benchmark_optimal: bool
    has_benchmark_optimal_cost: bool


@dataclass(frozen=True)
class LoadedEvalUnit:
    """Validated ``schema_version=3`` Eval Unit loaded from disk for offline comparison."""

    run_id: str
    run_dir: Path
    config: dict[str, Any]
    summary_df: pd.DataFrame
    results_df: pd.DataFrame


def resolve_compare_node_metric_label(loaded_units: Sequence[LoadedEvalUnit]) -> str:
    """Return shared node metric label across compared units, or generic fallback when mixed."""
    labels = {str(unit.config.get("node_metric_label", "Nodes Generated")) for unit in loaded_units}
    return next(iter(labels)) if len(labels) == 1 else "Search Nodes/Slots"


def _compute_spearman(yt: np.ndarray, yp: np.ndarray) -> float:
    if yt.size < 2:
        return 0.0
    rank_true = pd.Series(yt).rank(method="average").to_numpy(dtype=np.float64)
    rank_pred = pd.Series(yp).rank(method="average").to_numpy(dtype=np.float64)
    if float(np.std(rank_true)) == 0.0 or float(np.std(rank_pred)) == 0.0:
        return 0.0
    corr = float(np.corrcoef(rank_true, rank_pred)[0, 1])
    return corr if math.isfinite(corr) else 0.0


def build_accuracy_bins(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, float | int]]:
    """Aggregate distance-binned accuracy statistics for plotting and offline comparison."""
    true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(true_arr) & np.isfinite(pred_arr) & (true_arr > 0.0)
    if not np.any(mask):
        return []

    yt = true_arr[mask]
    yp = pred_arr[mask]
    rounded = np.round(yt, 3)
    unique_vals = np.unique(rounded)

    bins: list[dict[str, float | int]] = []
    if unique_vals.size <= 40:
        for dist_val in unique_vals:
            idx = rounded == dist_val
            diff = yp[idx] - yt[idx]
            abs_err = np.abs(diff)
            bins.append(
                {
                    "distance": float(dist_val),
                    "count": int(diff.size),
                    "mae": float(np.mean(abs_err)),
                    "std": float(np.std(abs_err, ddof=0)),
                    "bias": float(np.mean(diff)),
                    "overest_rate": float(np.mean(diff > OVERESTIMATION_EPS)),
                }
            )
    else:
        edges = np.linspace(float(yt.min()), float(yt.max()), 21)
        bin_indices = np.clip(np.digitize(yt, edges[1:-1], right=True), 0, 19)
        for b_idx in range(20):
            idx = bin_indices == b_idx
            if not np.any(idx):
                continue
            diff = yp[idx] - yt[idx]
            abs_err = np.abs(diff)
            bins.append(
                {
                    "distance": float(0.5 * (edges[b_idx] + edges[b_idx + 1])),
                    "count": int(diff.size),
                    "mae": float(np.mean(abs_err)),
                    "std": float(np.std(abs_err, ddof=0)),
                    "bias": float(np.mean(diff)),
                    "overest_rate": float(np.mean(diff > OVERESTIMATION_EPS)),
                }
            )
    return bins


def compute_distance_accuracy_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    edge_dst_idx: np.ndarray | None = None,
    edge_step_cost: np.ndarray | None = None,
    q_action_regret: float | None = None,
) -> dict[str, float] | None:
    """Compute canonical Stage 1 accuracy metrics over finite positive-target states.

    Positive ``diff = y_pred - y_true`` indicates overestimation.
    """
    true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"y_true and y_pred must have matching lengths, got {true_arr.shape[0]} and {pred_arr.shape[0]}."
        )

    valid_row = np.isfinite(true_arr) & np.isfinite(pred_arr) & (true_arr > 0.0)
    if not np.any(valid_row):
        return None

    yt = true_arr[valid_row]
    yp = pred_arr[valid_row]
    diff = yp - yt

    mean_true = float(np.mean(yt))
    ss_total = float(np.sum((yt - mean_true) ** 2))
    ss_residual = float(np.sum(diff**2))
    if ss_total > 0.0:
        r_squared = float(1.0 - (ss_residual / ss_total))
    else:
        r_squared = 1.0 if ss_residual == 0.0 else 0.0

    mean_pred = float(np.mean(yp))
    std_true = float(np.std(yt))
    std_pred = float(np.std(yp))
    if std_true == 0.0 or std_pred == 0.0:
        pearson_corr = 1.0 if std_true == std_pred else 0.0
    else:
        corr = float(np.corrcoef(yt, yp)[0, 1])
        pearson_corr = corr if math.isfinite(corr) else 0.0
    ccc_denominator = std_true**2 + std_pred**2 + (mean_true - mean_pred) ** 2
    ccc = (
        float(2.0 * pearson_corr * std_true * std_pred / ccc_denominator)
        if ccc_denominator > 0.0
        else 1.0
    )

    metrics: dict[str, float] = {
        "mae": float(np.mean(np.abs(diff))),
        "bias": float(np.mean(diff)),
        "overest_rate": float(np.mean(diff > OVERESTIMATION_EPS)),
        "overest_p95": float(np.quantile(np.maximum(0.0, diff), 0.95)),
        "spearman": _compute_spearman(yt, yp),
        "r_squared": r_squared,
        "ccc": ccc,
    }

    if edge_dst_idx is not None and edge_step_cost is not None:
        dst_arr = np.asarray(edge_dst_idx, dtype=np.int64).reshape(-1)
        cost_arr = np.asarray(edge_step_cost, dtype=np.float64).reshape(-1)
        if dst_arr.shape != true_arr.shape or cost_arr.shape != true_arr.shape:
            raise ValueError("edge_dst_idx and edge_step_cost must match y_true length.")
        # Index on the uncompacted 0..N-1 arrays so non-finite rows never shift indices.
        is_goal = dst_arr == EDGE_DST_GOAL
        is_internal = (dst_arr >= 0) & (dst_arr < pred_arr.shape[0])
        safe_dst = np.where(is_internal, dst_arr, 0)
        dst_pred = np.where(is_goal, 0.0, pred_arr[safe_dst])
        dst_valid = is_goal | (is_internal & valid_row[safe_dst])
        edge_mask = valid_row & dst_valid & np.isfinite(cost_arr) & (cost_arr >= 0.0)
        if np.any(edge_mask):
            violation = np.maximum(
                0.0, pred_arr[edge_mask] - dst_pred[edge_mask] - cost_arr[edge_mask]
            )
            metrics["consistency_violation"] = float(np.mean(violation))

    if q_action_regret is not None and math.isfinite(float(q_action_regret)):
        metrics["q_action_regret"] = float(q_action_regret)

    return metrics


def is_result_optimal(
    *,
    solved: bool,
    path_cost: float | None,
    benchmark_optimal_path_cost: float | None,
    matches_optimal_path: bool | None,
    benchmark_verification_error: str | None,
) -> bool:
    """Determine whether a single search result is verified optimal."""
    if not solved or benchmark_verification_error is not None:
        return False
    if matches_optimal_path is False:
        return False
    if matches_optimal_path is True:
        return True
    if benchmark_optimal_path_cost is not None and path_cost is not None:
        return float(path_cost) <= float(benchmark_optimal_path_cost) + OPTIMAL_COST_TOL
    return False


def summarize_search_config(
    results_df: pd.DataFrame,
    *,
    config_id: str,
    expansion_margin: float,
    cost_weight: float,
    batch_size: int,
    is_representative: bool,
    n_requested: int,
    early_stopped: bool,
    has_benchmark_optimal: bool,
    has_benchmark_optimal_cost: bool,
) -> SearchConfigSummary:
    """Summarize one sweep configuration's raw results into canonical metrics."""
    n_attempted = int(len(results_df))
    if n_attempted == 0:
        return SearchConfigSummary(
            config_id=config_id,
            is_representative=is_representative,
            expansion_margin=float(expansion_margin),
            cost_weight=float(cost_weight),
            batch_size=int(batch_size),
            workload_scope=classify_workload_scope(batch_size),
            gpu_workload_eligible=is_gpu_workload_batch_size(batch_size),
            n_requested=int(n_requested),
            n_attempted=0,
            n_solved=0,
            early_stopped=bool(early_stopped),
            success_rate=0.0,
            nodes_median=float("nan"),
            nodes_mean=float("nan"),
            time_s_median=float("nan"),
            time_s_mean=float("nan"),
            path_cost=float("nan"),
            n_optimal=0 if has_benchmark_optimal else None,
            optimal_rate=0.0 if has_benchmark_optimal else None,
            cost_gap=float("nan") if has_benchmark_optimal_cost else None,
        )

    solved_mask = results_df["solved"].astype(bool)
    solved_df = results_df[solved_mask]
    n_solved = int(len(solved_df))
    success_rate = float(n_solved / n_attempted)

    if n_solved > 0:
        nodes_vals = pd.to_numeric(solved_df["nodes_generated"], errors="coerce").dropna()
        time_vals = pd.to_numeric(solved_df["search_time_s"], errors="coerce").dropna()
        cost_vals = pd.to_numeric(solved_df["path_cost"], errors="coerce").dropna()
        nodes_median = float(nodes_vals.median()) if not nodes_vals.empty else float("nan")
        nodes_mean = float(nodes_vals.mean()) if not nodes_vals.empty else float("nan")
        time_s_median = float(time_vals.median()) if not time_vals.empty else float("nan")
        time_s_mean = float(time_vals.mean()) if not time_vals.empty else float("nan")
        path_cost = float(cost_vals.mean()) if not cost_vals.empty else float("nan")
    else:
        nodes_median = float("nan")
        nodes_mean = float("nan")
        time_s_median = float("nan")
        time_s_mean = float("nan")
        path_cost = float("nan")

    n_optimal: int | None = None
    optimal_rate: float | None = None
    if has_benchmark_optimal:
        n_optimal = int(results_df["is_optimal"].fillna(False).astype(bool).sum())
        optimal_rate = float(n_optimal / n_attempted)

    cost_gap: float | None = None
    if has_benchmark_optimal_cost:
        if n_solved > 0 and "cost_gap" in solved_df.columns:
            gap_vals = pd.to_numeric(solved_df["cost_gap"], errors="coerce").dropna()
            cost_gap = float(gap_vals.mean()) if not gap_vals.empty else float("nan")
        else:
            cost_gap = float("nan")

    return SearchConfigSummary(
        config_id=config_id,
        is_representative=is_representative,
        expansion_margin=float(expansion_margin),
        cost_weight=float(cost_weight),
        batch_size=int(batch_size),
        workload_scope=classify_workload_scope(batch_size),
        gpu_workload_eligible=is_gpu_workload_batch_size(batch_size),
        n_requested=int(n_requested),
        n_attempted=n_attempted,
        n_solved=n_solved,
        early_stopped=bool(early_stopped),
        success_rate=success_rate,
        nodes_median=nodes_median,
        nodes_mean=nodes_mean,
        time_s_median=time_s_median,
        time_s_mean=time_s_mean,
        path_cost=path_cost,
        n_optimal=n_optimal,
        optimal_rate=optimal_rate,
        cost_gap=cost_gap,
    )
