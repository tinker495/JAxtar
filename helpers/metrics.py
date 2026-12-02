from typing import Any, Dict, List, Optional

import numpy as np


def compute_distance_accuracy_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    bucket_edges: tuple[float, float] | None = None,
) -> Optional[Dict[str, float]]:
    """Compute distance prediction accuracy metrics over finite positive-target states.

    Positive ``diff = y_pred - y_true`` indicates overestimation. Empty distance buckets
    are omitted so downstream scalar loggers never receive NaN entries.
    """
    true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"y_true and y_pred must have matching lengths, got {true_arr.shape[0]} and {pred_arr.shape[0]}."
        )

    mask = np.isfinite(true_arr) & np.isfinite(pred_arr) & (true_arr > 0.0)
    if not np.any(mask):
        return None

    yt = true_arr[mask]
    yp = pred_arr[mask]
    diff = yp - yt

    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    bias = float(np.mean(diff))
    overestimation_rate = float(np.mean(diff > 0.0))

    mean_true = float(np.mean(yt))
    ss_total = float(np.sum((yt - mean_true) ** 2))
    ss_residual = float(np.sum((yt - yp) ** 2))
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
        pearson_corr = float(np.corrcoef(yt, yp)[0, 1])

    numerator = 2.0 * pearson_corr * std_true * std_pred
    denominator = std_true**2 + std_pred**2 + (mean_true - mean_pred) ** 2
    ccc = float(numerator / denominator) if denominator > 0.0 else 1.0

    if bucket_edges is None:
        q33_val, q67_val = np.quantile(yt, [1.0 / 3.0, 2.0 / 3.0])
        q33, q67 = float(q33_val), float(q67_val)
    else:
        q33, q67 = float(bucket_edges[0]), float(bucket_edges[1])

    metrics: Dict[str, float] = {
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "overestimation_rate": overestimation_rate,
        "r_squared": r_squared,
        "ccc": ccc,
        "count": float(yt.size),
        "bucket_q33": q33,
        "bucket_q67": q67,
    }

    bucket_masks = (
        ("near", yt <= q33),
        ("mid", (yt > q33) & (yt <= q67)),
        ("far", yt > q67),
    )
    for bucket_name, bucket_mask in bucket_masks:
        if np.any(bucket_mask):
            bucket_diff = diff[bucket_mask]
            metrics[f"{bucket_name}_mae"] = float(np.mean(np.abs(bucket_diff)))
            metrics[f"{bucket_name}_bias"] = float(np.mean(bucket_diff))

    return metrics


def collect_accuracy_pairs(results: List[Dict]) -> tuple[np.ndarray, np.ndarray, bool]:
    """Collect finite positive-distance (actual, estimated) pairs from evaluation results.

    Prefers benchmark optimal paths exclusively when present so suboptimal search paths
    do not dilute accuracy measurements.
    """
    results_with_analysis = [r for r in results if r.get("path_analysis")]
    optimal_path_results = [
        r for r in results_with_analysis if r.get("used_optimal_path_for_analysis")
    ]
    has_optimal_path_used = bool(optimal_path_results)
    target_results = optimal_path_results if has_optimal_path_used else results_with_analysis

    all_actual_dists: list[float] = []
    all_estimated_dists: list[float] = []
    for r in target_results:
        analysis_data = r.get("path_analysis")
        if analysis_data and analysis_data.get("actual") and analysis_data.get("estimated"):
            all_actual_dists.extend(analysis_data["actual"])
            all_estimated_dists.extend(analysis_data["estimated"])

    if not all_actual_dists:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), has_optimal_path_used

    actual_arr = np.asarray(all_actual_dists, dtype=np.float64)
    estimated_arr = np.asarray(all_estimated_dists, dtype=np.float64)
    valid = np.isfinite(actual_arr) & np.isfinite(estimated_arr) & (actual_arr > 0.0)
    return actual_arr[valid], estimated_arr[valid], has_optimal_path_used


def calculate_heuristic_metrics(results: List[Dict]) -> Optional[Dict[str, Any]]:
    """Calculate distance accuracy metrics from evaluation results."""
    actual_arr, estimated_arr, has_optimal_path_used = collect_accuracy_pairs(results)
    if actual_arr.size == 0:
        return None

    computed = compute_distance_accuracy_metrics(actual_arr, estimated_arr)
    if computed is None:
        return None

    result: Dict[str, Any] = dict(computed)
    result["has_optimal_path_used"] = has_optimal_path_used
    return result


def calculate_benchmark_metrics(results: List[Dict]) -> Dict[str, float]:
    """Calculates benchmark-specific metrics (cost gap, action gap, optimal path matching)."""
    metrics = {}

    # --- Cost Metrics ---
    solved_with_opt_cost = [
        r
        for r in results
        if r.get("solved")
        and r.get("benchmark_has_optimal_action_sequence")
        and r.get("benchmark_optimal_path_cost") is not None
        and r.get("path_cost") is not None
    ]

    if solved_with_opt_cost:
        avg_optimal = float(
            np.mean([r["benchmark_optimal_path_cost"] for r in solved_with_opt_cost])
        )
        path_costs = [r["path_cost"] for r in solved_with_opt_cost]
        avg_path_cost = float(np.mean(path_costs))
        cost_gap = avg_path_cost - avg_optimal
        metrics.update(
            {
                "avg_optimal_cost": avg_optimal,
                "avg_path_cost": avg_path_cost,
                "avg_cost_gap": cost_gap,
                "solved_with_optimal_cost": len(solved_with_opt_cost),
            }
        )

    # --- Length/Action Metrics ---
    solved_with_opt_length = [
        r
        for r in results
        if r.get("solved")
        and r.get("benchmark_optimal_action_count") is not None
        and r.get("path_action_count") is not None
    ]

    if solved_with_opt_length:
        avg_opt_actions = float(
            np.mean([r["benchmark_optimal_action_count"] for r in solved_with_opt_length])
        )
        avg_path_actions = float(np.mean([r["path_action_count"] for r in solved_with_opt_length]))
        action_gap = avg_path_actions - avg_opt_actions
        metrics.update(
            {
                "avg_optimal_actions": avg_opt_actions,
                "avg_path_actions": avg_path_actions,
                "avg_action_gap": action_gap,
                "solved_with_optimal_length": len(solved_with_opt_length),
            }
        )

    # --- Verification-based optimality (regardless of action sequence availability) ---
    verification_matches = [
        r["matches_optimal_path"] for r in results if r.get("matches_optimal_path") is not None
    ]
    if verification_matches:
        verified_exact_matches = sum(1 for m in verification_matches if m)
        metrics["exact_optimal_path_rate"] = verified_exact_matches / len(verification_matches)
        metrics["exact_optimal_path_count"] = verified_exact_matches

    return metrics
