"""Stage 3 unified EvalReporter, Eval Unit (5-file) I/O, and offline 3-file comparison."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from rich.console import Console

from helpers.logger import BaseLogger
from helpers.metrics import (
    COMPARE_ACCURACY_COLUMNS,
    EVAL_UNIT_SCHEMA_VERSION,
    AccuracyReport,
    LoadedEvalUnit,
    SearchSweepReport,
    resolve_compare_node_metric_label,
)
from helpers.plots import plot_compare_summary, plot_eval_summary
from helpers.summaries import create_accuracy_panel, create_search_summary_table
from helpers.util import convert_to_serializable_dict, runtime_provenance

RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    "config_id",
    "expansion_margin",
    "cost_weight",
    "batch_size",
    "seed",
    "solved",
    "search_time_s",
    "nodes_generated",
    "path_cost",
    "path_action_count",
    "benchmark_optimal_path_cost",
    "matches_optimal_path",
    "cost_gap",
    "is_optimal",
    "benchmark_verification_error",
    "path_actions",
)


def _write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    sanitized = convert_to_serializable_dict(payload)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(sanitized, handle, indent=2, allow_nan=False)


def _filter_results_df(results_df: pd.DataFrame) -> pd.DataFrame:
    """Enforce the primitive scalar + opt-in ``xtr_*`` column whitelist for ``results.csv``."""
    base_cols = [col for col in RESULTS_CSV_COLUMNS if col in results_df.columns]
    xtr_cols = sorted(col for col in results_df.columns if str(col).startswith("xtr_"))
    ordered = base_cols + xtr_cols
    if not ordered:
        return pd.DataFrame(columns=list(RESULTS_CSV_COLUMNS))
    return results_df[ordered].copy()


def write_eval_unit(
    output_dir: Path,
    *,
    config_payload: dict[str, Any],
    summary_df: pd.DataFrame,
    results_df: pd.DataFrame,
    figure: plt.Figure,
) -> Path:
    """Write the 4 structured files of a 5-file Eval Unit (``console.log`` owned by caller)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    full_config = {
        "schema_version": EVAL_UNIT_SCHEMA_VERSION,
        **config_payload,
        "runtime_provenance": runtime_provenance(),
    }
    _write_strict_json(output_dir / "config.json", full_config)
    summary_df.to_csv(output_dir / "summary.csv", index=False)
    _filter_results_df(results_df).to_csv(output_dir / "results.csv", index=False)
    figure.savefig(output_dir / "eval_summary.png", dpi=150, bbox_inches="tight")
    return output_dir


def disambiguate_run_ids(paths: Sequence[Path]) -> list[str]:
    """Derive collision-free relative run IDs from resolved paths."""
    if not paths:
        raise ValueError("At least one run directory path is required.")
    resolved = [Path(p).expanduser().resolve() for p in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Duplicate run directory paths are not allowed in comparison inputs.")
    if len(resolved) == 1:
        return [resolved[0].name]

    try:
        common_root = Path(os.path.commonpath([str(p) for p in resolved]))
    except ValueError:
        return [str(p) for p in resolved]

    run_ids: list[str] = []
    for path in resolved:
        rel = str(path.relative_to(common_root))
        run_ids.append(path.name if rel in ("", ".") else rel)
    return run_ids


def load_eval_unit(run_dir: Path, *, run_id: str) -> LoadedEvalUnit:
    """Load and validate a ``schema_version=3`` Eval Unit (rejecting legacy or compare dirs)."""
    resolved = Path(run_dir).expanduser().resolve()
    config_path = resolved / "config.json"
    if not config_path.is_file():
        raise ValueError(
            f"Directory '{run_dir}' is missing config.json. "
            f"jaxtar benchmark compare requires schema_version={EVAL_UNIT_SCHEMA_VERSION} Eval Units."
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read config.json in '{run_dir}': {exc}") from exc

    if not isinstance(config, dict) or config.get("schema_version") != EVAL_UNIT_SCHEMA_VERSION:
        found = config.get("schema_version") if isinstance(config, dict) else None
        raise ValueError(
            f"Unsupported Eval Unit schema in '{run_dir}' (found schema_version={found!r}, "
            f"expected {EVAL_UNIT_SCHEMA_VERSION}). Legacy evaluation directories are not supported."
        )

    mode = config.get("mode")
    if mode == "compare":
        raise ValueError(
            f"Directory '{run_dir}' is a Comparison Report (mode='compare') and cannot be "
            f"passed recursively into jaxtar benchmark compare."
        )
    if mode not in ("single", "sweep"):
        raise ValueError(
            f"Invalid Eval Unit mode={mode!r} in '{run_dir}'; expected 'single' or 'sweep'."
        )

    summary_path = resolved / "summary.csv"
    results_path = resolved / "results.csv"
    if not summary_path.is_file() or not results_path.is_file():
        raise ValueError(
            f"Eval Unit '{run_dir}' is incomplete: expected summary.csv and results.csv."
        )

    summary_df = pd.read_csv(summary_path)
    results_df = pd.read_csv(results_path)
    return LoadedEvalUnit(
        run_id=run_id,
        run_dir=resolved,
        config=config,
        summary_df=summary_df,
        results_df=results_df,
    )


class EvalReporter:
    """Unified Stage 3 reporter owning remote ``Eval/`` tags and local 5-file Eval Units."""

    def __init__(self, logger: BaseLogger | None = None) -> None:
        self.logger = logger

    def log_accuracy_only(self, accuracy_report: AccuracyReport, *, step: int) -> None:
        """Emit only ``Eval/accuracy/*`` scalars for periodic training evaluation steps."""
        if self.logger is None or not accuracy_report.metrics:
            return
        payload = {f"Eval/accuracy/{k}": float(v) for k, v in accuracy_report.metrics.items()}
        self.logger.log_scalars(payload, step)

    def report_evaluation(
        self,
        *,
        output_dir: Path,
        config_payload: dict[str, Any],
        accuracy_report: AccuracyReport | None,
        search_report: SearchSweepReport,
        step: int = 0,
        emit_accuracy_scalars: bool = True,
        console: Console | None = None,
        title_prefix: str = "",
    ) -> Path:
        """Render plot, write 5-file Eval Unit (structured 4 files), print console, and log remotely."""
        mode = "sweep" if len(search_report.summary_df) > 1 else "single"
        full_payload = {
            **config_payload,
            "mode": mode,
            "node_metric_label": search_report.node_metric_label,
            "representative_config": search_report.representative_config,
            "configs": search_report.configs,
            "accuracy": accuracy_report.to_config_dict() if accuracy_report is not None else None,
        }

        fig = plot_eval_summary(
            accuracy_report=accuracy_report,
            results_df=search_report.results_df,
            summary_df=search_report.summary_df,
            node_metric_label=search_report.node_metric_label,
            title_prefix=title_prefix,
        )
        try:
            # Always persist eval_summary.png before calling logger.log_figure.
            write_eval_unit(
                output_dir,
                config_payload=full_payload,
                summary_df=search_report.summary_df,
                results_df=search_report.results_df,
                figure=fig,
            )

            if console is not None:
                if accuracy_report is not None:
                    console.print(create_accuracy_panel(accuracy_report))
                console.print(
                    create_search_summary_table(
                        search_report.summary_df,
                        node_metric_label=search_report.node_metric_label,
                        is_compare=False,
                    )
                )

            if self.logger is not None:
                scalars: dict[str, float] = {}
                if emit_accuracy_scalars and accuracy_report is not None:
                    for key, val in accuracy_report.metrics.items():
                        scalars[f"Eval/accuracy/{key}"] = float(val)
                for key, val in search_report.representative_summary.to_remote_scalars().items():
                    scalars[f"Eval/search/{key}"] = float(val)
                if scalars:
                    self.logger.log_scalars(scalars, step)

                summary_df = search_report.summary_df
                if not summary_df.empty:
                    self.logger.log_table(
                        "Eval/tables/summary",
                        list(summary_df.columns),
                        summary_df.values.tolist(),
                        step,
                    )
                self.logger.log_figure("Eval/plots/summary", fig, step)
        finally:
            plt.close(fig)

        return output_dir


def _append_compare_accuracy_columns(
    summary_df: pd.DataFrame, unit: LoadedEvalUnit
) -> pd.DataFrame:
    df = summary_df.copy()
    df.insert(0, "run_id", unit.run_id)
    acc = unit.config.get("accuracy")
    metrics = acc.get("metrics", {}) if isinstance(acc, dict) else {}
    meta = acc.get("eval_set_meta", {}) if isinstance(acc, dict) else {}

    df["source_tier"] = meta.get("source_tier")
    for col in COMPARE_ACCURACY_COLUMNS:
        if col == "source_tier":
            continue
        metric_key = col.removeprefix("accuracy_")
        val = metrics.get(metric_key)
        df[col] = float(val) if val is not None else float("nan")
    return df


def compare_eval_units(
    run_dirs: Sequence[Path],
    *,
    output_dir: Path,
    console: Console | None = None,
) -> Path:
    """Compare >=2 ``schema_version=3`` Eval Units and write a 3-file Comparison Report."""
    if len(run_dirs) < 2:
        raise ValueError(
            f"jaxtar benchmark compare requires at least 2 Eval Unit directories, got {len(run_dirs)}."
        )
    for directory in run_dirs:
        if not Path(directory).expanduser().is_dir():
            raise ValueError(f"Run directory does not exist: {directory}")

    run_ids = disambiguate_run_ids(run_dirs)
    loaded_units = [
        load_eval_unit(run_dir, run_id=run_id)
        for run_dir, run_id in zip(run_dirs, run_ids, strict=True)
    ]

    summary_parts = [_append_compare_accuracy_columns(u.summary_df, u) for u in loaded_units]
    combined_summary_df = pd.concat(summary_parts, ignore_index=True)

    source_runs: list[dict[str, Any]] = []
    for unit in loaded_units:
        acc = unit.config.get("accuracy")
        meta = acc.get("eval_set_meta", {}) if isinstance(acc, dict) else {}
        source_runs.append(
            {
                "run_id": unit.run_id,
                "run_dir": str(unit.run_dir),
                "mode": unit.config.get("mode"),
                "puzzle_key": meta.get("puzzle_key"),
                "source_tier": meta.get("source_tier"),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    config_payload = {
        "schema_version": EVAL_UNIT_SCHEMA_VERSION,
        "mode": "compare",
        "source_runs": source_runs,
        "runtime_provenance": runtime_provenance(),
    }

    fig = plot_compare_summary(loaded_units=loaded_units)
    try:
        _write_strict_json(output_dir / "config.json", config_payload)
        combined_summary_df.to_csv(output_dir / "summary.csv", index=False)
        fig.savefig(output_dir / "eval_summary.png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    if console is not None:
        console.print(
            create_search_summary_table(
                combined_summary_df,
                node_metric_label=resolve_compare_node_metric_label(loaded_units),
                is_compare=True,
            )
        )

    return output_dir
