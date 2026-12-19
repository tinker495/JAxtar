"""Pure Stage 2 search sweep evaluator and shared Stage 0/config helpers."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Union

import jax
import pandas as pd
from puxle import Puzzle
from puxle.benchmark import Benchmark, BenchmarkSample
from rich.console import Console

from config.pydantic_models import EvalOptions, PuzzleOptions
from helpers.eval_set import (
    DistanceEvalSet,
    build_benchmark_optimal_eval_set,
    build_trajectory_eval_set,
)
from helpers.formatting import human_format
from helpers.metrics import (
    GPU_WORKLOAD_MIN_BATCH_SIZE,
    SMOKE_MAX_BATCH_SIZE,
    SearchConfigSummary,
    SearchSweepReport,
    classify_workload_scope,
    format_config_id,
    is_gpu_workload_batch_size,
    summarize_search_config,
)
from helpers.rich_progress import trange
from heuristic.heuristic_base import Heuristic
from JAxtar.search_build_spec import SearchBuildSpec
from neural_util.neural_distance_base import NeuralDistanceBase
from qfunction.q_base import QFunction


def _model_observability_fields(search_model: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(search_model, NeuralDistanceBase):
        return search_model.display_metadata(), {
            "model_source": str(search_model.runtime_metadata.get("model_source", "analytical")),
            "model_backbone": search_model.blueprint.backbone.kind,
            "model_head": search_model.blueprint.head.kind,
            "aqt_cfg": search_model.aqt_cfg,
        }
    return {}, {
        "model_source": "analytical",
        "model_backbone": None,
        "model_head": None,
        "aqt_cfg": None,
    }


def build_stage0_eval_set(
    puzzle: Puzzle,
    *,
    benchmark: Benchmark | None = None,
    benchmark_name: str | None = None,
    benchmark_args: Mapping[str, Any] | None = None,
    k_max: int = 50,
    using_hindsight_target: bool = False,
) -> DistanceEvalSet | None:
    """Build Stage 0 ``DistanceEvalSet`` via strict 2-tier ``None``-chaining.

    Tries ``benchmark_optimal`` first when a benchmark is present; if no optimal action
    sequences exist (or no benchmark is given), falls back to deterministic fixed-seed
    ``trajectory_upper_bound``.
    """
    if benchmark is not None and benchmark_name:
        eval_set = build_benchmark_optimal_eval_set(
            puzzle,
            benchmark,
            benchmark_name=benchmark_name,
            benchmark_args=benchmark_args,
        )
        if eval_set is not None:
            return eval_set
    return build_trajectory_eval_set(
        puzzle,
        k_max,
        using_hindsight_target=using_hindsight_target,
    )


def build_eval_config_payload(
    *,
    puzzle_opts: PuzzleOptions,
    search_model: Any,
    search_model_name: str,
    run_label: str,
    eval_options: EvalOptions,
    benchmark_name: str | None = None,
    benchmark_args: Mapping[str, Any] | None = None,
    benchmark_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the top-level ``config.json`` v2 metadata shared across benchmark and train eval."""
    model_metadata, model_summary = _model_observability_fields(search_model)
    payload: dict[str, Any] = {
        "run_label": run_label,
        "puzzle_options": puzzle_opts.model_dump(),
        "model": {
            "role": search_model_name,
            "class_name": search_model.__class__.__name__,
            "metadata": model_metadata,
            **model_summary,
        },
        "eval_options": eval_options.model_dump(),
        "benchmark": (
            {
                "name": benchmark_name,
                "args": dict(benchmark_args) if benchmark_args else {},
                **(dict(benchmark_meta) if benchmark_meta else {}),
            }
            if benchmark_name
            else None
        ),
    }
    return payload


class SearchSweepEvaluator:
    """Pure Stage 2 search sweep executor producing an immutable ``SearchSweepReport``."""

    def __init__(
        self,
        *,
        puzzle: Puzzle,
        puzzle_name: str,
        search_model: Union[Heuristic, QFunction],
        search_model_name: str,
        search_builder_fn: Callable,
        eval_options: EvalOptions,
        puzzle_opts: PuzzleOptions,
        node_metric_label: str | None = None,
        run_label: str | None = None,
        uses_expansion_margin: bool = True,
        benchmark: Benchmark | None = None,
        benchmark_name: str | None = None,
        benchmark_cli_options: Mapping[str, Any] | None = None,
        console: Console | None = None,
    ) -> None:
        self.puzzle = puzzle
        self.puzzle_name = puzzle_name
        self.search_model = search_model
        self.search_model_name = search_model_name
        self.search_builder_fn = search_builder_fn
        self.eval_options = eval_options
        self.puzzle_opts = puzzle_opts
        self.node_metric_label = node_metric_label or "Nodes Generated"
        self.run_label = run_label or search_model_name
        self.uses_expansion_margin = bool(uses_expansion_margin)
        self.benchmark = benchmark
        self.benchmark_name = benchmark_name
        cli_opts = dict(benchmark_cli_options) if benchmark_cli_options else {}
        self.benchmark_sample_ids: Iterable[Any] | None = cli_opts.get("sample_ids")
        self.benchmark_sample_limit: int | None = cli_opts.get("sample_limit")
        self.console = console if console is not None else Console()

        self._benchmark_total_samples: int | None = None
        self._selected_benchmark_ids: list[Any] | None = None
        self._sample_cache: dict[Any, BenchmarkSample] = {}

    @property
    def benchmark_meta(self) -> dict[str, Any] | None:
        if self.benchmark is None:
            return None
        return {
            "total_available_samples": self._benchmark_total_samples,
            "selected_sample_ids": list(self._selected_benchmark_ids or []),
            "sample_limit": self.benchmark_sample_limit,
        }

    def _get_benchmark_sample(self, sample_id: Any) -> BenchmarkSample:
        assert self.benchmark is not None
        if sample_id not in self._sample_cache:
            self._sample_cache[sample_id] = self.benchmark.get_sample(sample_id, include_path=False)
        return self._sample_cache[sample_id]

    def _prepare_eval_inputs(self) -> list[int]:
        if self.benchmark is None:
            limit = self.eval_options.num_eval
            if limit < 0:
                raise ValueError("num_eval must be non-negative when no benchmark is provided.")
            return list(range(limit))

        sample_ids = self.benchmark.sample_ids()
        available_ids = sample_ids if isinstance(sample_ids, range) else list(sample_ids)
        if not available_ids:
            raise ValueError(f"Benchmark '{self.benchmark_name}' provided no sample ids.")

        self._benchmark_total_samples = len(available_ids)
        if self.benchmark_sample_ids is not None:
            available_lookup = (
                available_ids if isinstance(available_ids, range) else set(available_ids)
            )
            selected = [sid for sid in self.benchmark_sample_ids if sid in available_lookup]
            if not selected:
                raise ValueError(
                    "None of the provided sample IDs were found in the benchmark dataset."
                )
        else:
            limit = self.benchmark_sample_limit
            if limit is None or limit < 0:
                limit = self.eval_options.num_eval
            selected = available_ids if limit is None or limit < 0 else available_ids[:limit]
            if isinstance(selected, range):
                selected = list(selected)

        self._selected_benchmark_ids = selected
        return selected

    def _resolve_sweep_grid(self) -> list[tuple[float, float, int]]:
        expansion_margins = (
            list(self.eval_options.expansion_margin)
            if isinstance(self.eval_options.expansion_margin, list)
            else [self.eval_options.expansion_margin]
        )
        cost_weights = (
            list(self.eval_options.cost_weight)
            if isinstance(self.eval_options.cost_weight, list)
            else [self.eval_options.cost_weight]
        )
        batch_sizes = (
            list(self.eval_options.batch_size)
            if isinstance(self.eval_options.batch_size, list)
            else [self.eval_options.batch_size]
        )

        if not self.uses_expansion_margin:
            if len(expansion_margins) > 1 or any(
                not math.isinf(float(em)) for em in expansion_margins
            ):
                self.console.print(
                    f"[yellow]Algorithm '{self.run_label}' does not use expansion_margin; "
                    f"collapsing expansion_margin sweep to ['inf'].[/yellow]"
                )
            expansion_margins = [float("inf")]

        return [
            (float(em), float(cw), int(bs))
            for em, cw, bs in itertools.product(expansion_margins, cost_weights, batch_sizes)
        ]

    def _evaluate_single_sample(self, identifier: Any, search_fn: Callable) -> dict[str, Any]:
        from .search_outcome import (
            build_evaluation_result_item,
            measure_search,
            normalise_search_result,
            with_solution_path,
        )

        benchmark_sample: BenchmarkSample | None = None
        if self.benchmark is not None:
            benchmark_sample = self._get_benchmark_sample(identifier)
            solve_config = benchmark_sample.solve_config
            state = benchmark_sample.state
            run_identifier = identifier
        else:
            seed = int(identifier)
            solve_config, state = self.puzzle.get_inits(jax.random.PRNGKey(seed))
            run_identifier = seed

        search_result, search_time = measure_search(search_fn, solve_config, state)
        outcome = normalise_search_result(
            search_result,
            emit_workload_signature=self.eval_options.emit_workload_signature,
        )
        if outcome.solved:
            # Skip path-level model inference; accuracy is computed once in Stage 1.
            outcome = with_solution_path(
                outcome,
                search_result,
                puzzle=self.puzzle,
                solve_config=solve_config,
                initial_state=state,
                heuristic=None,
                qfunction=None,
                benchmark=self.benchmark,
                benchmark_sample=benchmark_sample,
            )

        return build_evaluation_result_item(
            run_identifier=run_identifier,
            outcome=outcome,
            search_time_s=search_time,
            benchmark_sample=benchmark_sample,
        )

    def _run_single_config(
        self,
        *,
        search_fn: Callable,
        eval_inputs: list[Any],
    ) -> tuple[list[dict[str, Any]], bool]:
        num_puzzles = len(eval_inputs)
        results: list[dict[str, Any]] = []
        early_stopped = False

        pbar = trange(num_puzzles, desc="Running Evaluations")
        for idx in pbar:
            result_item = self._evaluate_single_sample(eval_inputs[idx], search_fn)
            results.append(result_item)

            solved_results = [r for r in results if r["solved"]]
            num_solved = len(solved_results)
            total_completed = idx + 1
            success_rate = (num_solved / total_completed) * 100.0

            has_opt = any(
                r["matches_optimal_path"] is not None
                or r["benchmark_optimal_path_cost"] is not None
                for r in results
            )
            if has_opt:
                opt_hits = sum(1 for r in results if r["is_optimal"])
                opt_rate = (opt_hits / total_completed) * 100.0
                pbar_desc: dict[str, Any] = {"Solve/Opt": f"{success_rate:.1f}%/{opt_rate:.1f}%"}
            else:
                pbar_desc = {"Solve": f"{success_rate:.1f}%"}

            if num_solved > 0:
                avg_time = sum(r["search_time_s"] for r in solved_results) / num_solved
                avg_nodes = sum(r["nodes_generated"] for r in solved_results) / num_solved
                path_costs = [r["path_cost"] for r in solved_results if r["path_cost"] is not None]
                pbar_desc["Avg Time"] = f"{avg_time:.2f}s"
                pbar_desc[f"Avg {self.node_metric_label}"] = human_format(avg_nodes)
                if path_costs:
                    avg_cost = sum(path_costs) / len(path_costs)
                    cost_gaps = [r["cost_gap"] for r in solved_results if r["cost_gap"] is not None]
                    if cost_gaps:
                        avg_gap = sum(cost_gaps) / len(cost_gaps)
                        pbar_desc["Cost (Gap)"] = f"{avg_cost:.2f} ({avg_gap:+.2f})"
                    else:
                        pbar_desc["Cost"] = f"{avg_cost:.2f}"
            pbar.set_description("Evaluating", desc_dict=pbar_desc)

            if (
                self.eval_options.use_early_stopping
                and total_completed >= self.eval_options.early_stop_patience
                and (num_solved / total_completed) < self.eval_options.early_stop_threshold
            ):
                early_stopped = True
                self.console.print(
                    f"[bold yellow]Early stopping triggered![/bold yellow] "
                    f"Success rate ({num_solved / total_completed:.2%}) below threshold "
                    f"({self.eval_options.early_stop_threshold:.2%}) after {total_completed} samples."
                )
                break

        return results, early_stopped

    def run(self) -> SearchSweepReport:
        """Execute all sweep configurations and return a structured ``SearchSweepReport``."""
        param_combinations = self._resolve_sweep_grid()
        eval_inputs = self._prepare_eval_inputs()
        is_sweep = len(param_combinations) > 1

        if is_sweep:
            self.console.print(
                f"Starting parameter sweep with {len(param_combinations)} configurations "
                f"({len(eval_inputs)} samples each)."
            )

        warmup_inputs = None
        if eval_inputs:
            warmup_id = eval_inputs[0]
            if self.benchmark is not None:
                warmup_sample = self._get_benchmark_sample(warmup_id)
                warmup_inputs = (warmup_sample.solve_config, warmup_sample.state)
            else:
                warmup_inputs = self.puzzle.get_inits(jax.random.PRNGKey(int(warmup_id)))

        # Prefer the first GPU-workload-eligible configuration (>= 1,024) as the
        # representative config so a small smoke in a mixed sweep never represents the run.
        rep_index = next(
            (
                i
                for i, (_, _, bs) in enumerate(param_combinations)
                if is_gpu_workload_batch_size(bs)
            ),
            0,
        )

        all_rows: list[dict[str, Any]] = []
        raw_summaries: list[tuple[str, float, float, int, bool, bool, list[dict[str, Any]]]] = []
        configs_meta: list[dict[str, Any]] = []

        for idx, (em, cw, bs) in enumerate(param_combinations):
            config_id = format_config_id(em, cw, bs)
            is_rep = idx == rep_index
            workload_scope = classify_workload_scope(bs)
            gpu_eligible = is_gpu_workload_batch_size(bs)
            if is_sweep:
                em_label = "inf" if math.isinf(em) else f"{em:g}"
                scope_tag = {
                    "gpu_workload": "",
                    "below_gpu_floor": " (below_gpu_floor <1024)",
                    "smoke": f" (smoke <={SMOKE_MAX_BATCH_SIZE})",
                }[workload_scope]
                self.console.rule(
                    f"[bold cyan]Run {idx + 1}/{len(param_combinations)}: "
                    f"em={em_label}, cw={cw:g}, bs={bs}{scope_tag}[/bold cyan]"
                )

            spec = SearchBuildSpec(
                expansion_margin=em,
                cost_weight=cw,
                bound_step=self.eval_options.bound_step,
                max_path_len=self.eval_options.max_path_len,
                show_compile_time=self.eval_options.show_compile_time,
                warmup_inputs=warmup_inputs,
                emit_workload_signature=self.eval_options.emit_workload_signature,
                sparse_branch_cap=self.eval_options.sparse_branch_cap,
            )
            search_fn = self.search_builder_fn(
                self.puzzle,
                self.search_model,
                bs,
                self.eval_options.get_max_node_size(bs),
                spec,
            )
            cfg_rows, early_stopped = self._run_single_config(
                search_fn=search_fn, eval_inputs=eval_inputs
            )
            for row in cfg_rows:
                row["config_id"] = config_id
                row["expansion_margin"] = em
                row["cost_weight"] = cw
                row["batch_size"] = bs
            all_rows.extend(cfg_rows)
            raw_summaries.append((config_id, em, cw, bs, is_rep, early_stopped, cfg_rows))
            configs_meta.append(
                {
                    "config_id": config_id,
                    "is_representative": is_rep,
                    "expansion_margin": em,
                    "cost_weight": cw,
                    "batch_size": bs,
                    "workload_scope": workload_scope,
                    "gpu_workload_eligible": gpu_eligible,
                }
            )

        has_benchmark_optimal = any(
            row["matches_optimal_path"] is not None
            or row["benchmark_optimal_path_cost"] is not None
            for row in all_rows
        )
        has_benchmark_optimal_cost = any(
            row["benchmark_optimal_path_cost"] is not None for row in all_rows
        )

        config_summaries: list[SearchConfigSummary] = []
        summary_rows: list[dict[str, Any]] = []
        for config_id, em, cw, bs, is_rep, early_stopped, cfg_rows in raw_summaries:
            cfg_df = pd.DataFrame(cfg_rows)
            summary = summarize_search_config(
                cfg_df,
                config_id=config_id,
                expansion_margin=em,
                cost_weight=cw,
                batch_size=bs,
                is_representative=is_rep,
                n_requested=len(eval_inputs),
                early_stopped=early_stopped,
                has_benchmark_optimal=has_benchmark_optimal,
                has_benchmark_optimal_cost=has_benchmark_optimal_cost,
            )
            config_summaries.append(summary)
            summary_rows.append(
                summary.to_row_dict(
                    include_optimal=has_benchmark_optimal,
                    include_cost_gap=has_benchmark_optimal_cost,
                )
            )

        summary_df = pd.DataFrame(summary_rows)
        results_df = pd.DataFrame(all_rows)
        rep_summary = config_summaries[rep_index]
        rep_config = configs_meta[rep_index]

        below_floor_batches = [
            int(cfg["batch_size"])
            for cfg in configs_meta
            if cfg["workload_scope"] == "below_gpu_floor"
        ]
        smoke_batches = [
            int(cfg["batch_size"]) for cfg in configs_meta if cfg["workload_scope"] == "smoke"
        ]
        if below_floor_batches:
            unique_below = ", ".join(str(b) for b in dict.fromkeys(below_floor_batches))
            self.console.print(
                f"[yellow]Note: batch_size={unique_below} (below_gpu_floor, < {GPU_WORKLOAD_MIN_BATCH_SIZE:,}) "
                "preserved as legacy/paper setting and excluded from GPU workload aggregation.[/yellow]"
            )
        if smoke_batches:
            unique_smoke = ", ".join(str(b) for b in dict.fromkeys(smoke_batches))
            self.console.print(
                f"[yellow]Note: batch_size={unique_smoke} (smoke <= {SMOKE_MAX_BATCH_SIZE}) "
                "marked functional smoke and excluded from GPU workload aggregation.[/yellow]"
            )

        if is_sweep:
            self.console.rule("[bold green]Sweep Complete[/bold green]")

        return SearchSweepReport(
            summary_df=summary_df,
            results_df=results_df,
            representative_summary=rep_summary,
            representative_config=rep_config,
            configs=configs_meta,
            node_metric_label=self.node_metric_label,
            has_benchmark_optimal=has_benchmark_optimal,
            has_benchmark_optimal_cost=has_benchmark_optimal_cost,
        )
