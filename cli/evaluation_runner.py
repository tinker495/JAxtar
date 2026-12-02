import concurrent.futures
import itertools
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Union

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xtructure.numpy as xnp
from puxle import Puzzle
from puxle.benchmark import Benchmark
from rich.console import Console

from config.pydantic_models import EvalOptions, PuzzleOptions
from helpers import human_format
from helpers.artifact_manager import ArtifactManager
from helpers.capture import tee_console
from helpers.config_printer import print_config
from helpers.eval_set import harvest_search_results_to_cache
from helpers.logger import BaseLogger
from helpers.metrics import calculate_benchmark_metrics, calculate_heuristic_metrics
from helpers.path_analysis import extract_heuristic_accuracy_data
from helpers.rich_progress import trange
from helpers.summaries import create_summary_panel
from heuristic.heuristic_base import Heuristic
from JAxtar.search_build_spec import SearchBuildSpec
from neural_util.neural_distance_base import NeuralDistanceBase
from qfunction.q_base import QFunction

from .comparison_generator import AccuracyReportInput, ComparisonGenerator
from .config_utils import enrich_config
from .search_outcome import (
    apply_benchmark_verification,
    attach_expansion_analysis,
    build_deferred_payload,
    build_evaluation_result_item,
    measure_search,
    normalise_search_result,
    with_solution_path,
)
from .verification import (
    BenchmarkVerification,
    benchmark_verification_from_exception,
    build_benchmark_action_strings,
    verify_benchmark_path,
)


_HEURISTIC_SCALAR_KEYS: tuple[str, ...] = (
    "mae",
    "rmse",
    "bias",
    "overestimation_rate",
    "r_squared",
    "ccc",
    "near_mae",
    "mid_mae",
    "far_mae",
)


def _plot_per_seed_expansion(
    *,
    results: list[dict],
    max_plots: int,
    scatter_max_points: int,
    max_node_size: int,
    output_dir: Path,
) -> None:
    """Save opt-in per-seed expansion and semantic tree plots locally (never logged remotely)."""
    if max_plots <= 0:
        return
    selected = [r for r in results if r.get("expansion_analysis")][:max_plots]
    if not selected:
        return

    from helpers.plots import (
        plot_expansion_distribution,
        plot_search_tree_semantic,
    )

    expansion_dir = output_dir / "expansion_plots"
    expansion_dir.mkdir(parents=True, exist_ok=True)
    for r in selected:
        fig = plot_expansion_distribution([r], scatter_max_points=scatter_max_points)
        fig.savefig(expansion_dir / f"expansion_dist_seed_{r['seed']}.png")
        plt.close(fig)
        try:
            fig_tree = plot_search_tree_semantic(r, max_points=max_node_size)
            fig_tree.savefig(expansion_dir / f"search_tree_semantic_seed_{r['seed']}.png")
            plt.close(fig_tree)
        except (ValueError, RuntimeError, AttributeError, OSError) as e:
            # Semantic tree plot is best-effort because some search families omit parent links.
            print(f"Warning: Failed to generate semantic search tree plot: {e}")


def _bulk_actual_estimated_batch(
    costs: jnp.ndarray,
    dists: jnp.ndarray,
    path_costs: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    actual = path_costs[:, None] - costs
    valid = jnp.isfinite(dists)
    return actual, dists, valid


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


class EvaluationRunner:
    def __init__(
        self,
        puzzle: Puzzle,
        puzzle_name: str,
        search_model: Union[Heuristic, QFunction],
        search_model_name: str,
        search_builder_fn: Callable,
        eval_options: EvalOptions,
        puzzle_opts: PuzzleOptions,
        output_dir: Optional[Path] = None,
        logger: Optional[BaseLogger] = None,
        step: int = 0,
        node_metric_label: Optional[str] = None,
        run_label: Optional[str] = None,
        **kwargs,
    ):
        self.puzzle = puzzle
        self.puzzle_name = puzzle_name
        self.search_model = search_model
        self.search_model_name = search_model_name
        self.search_builder_fn = search_builder_fn
        self.eval_options = eval_options
        self.puzzle_opts = puzzle_opts
        self.output_dir = output_dir
        self.logger = logger
        self.step = step
        self.console = Console()
        self.node_metric_label = node_metric_label or "Nodes Generated"
        self.kwargs = kwargs
        self.run_label = run_label or search_model_name
        self.benchmark: Optional[Benchmark] = kwargs.get("benchmark")
        self.benchmark_name: Optional[str] = kwargs.get("benchmark_name")
        benchmark_cli_options = kwargs.get("benchmark_cli_options", {})
        self.benchmark_sample_ids: Optional[Iterable] = benchmark_cli_options.get("sample_ids")
        self.benchmark_sample_limit: Optional[int] = benchmark_cli_options.get("sample_limit")
        self._benchmark_total_samples: Optional[int] = None
        self._selected_benchmark_ids: Optional[list] = None

        self.base_run_name = (
            self.eval_options.run_name
            if self.eval_options.run_name
            else f"{self.puzzle_name}_{self.run_label}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        )
        self.main_run_dir = (
            self.output_dir if self.output_dir else Path("runs") / self.base_run_name
        )
        self.main_run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.main_run_dir / "console.log"

    def run(self):
        model_metadata, model_summary = _model_observability_fields(self.search_model)

        pop_ratios = (
            self.eval_options.pop_ratio
            if isinstance(self.eval_options.pop_ratio, list)
            else [self.eval_options.pop_ratio]
        )
        cost_weights = (
            self.eval_options.cost_weight
            if isinstance(self.eval_options.cost_weight, list)
            else [self.eval_options.cost_weight]
        )
        batch_sizes = (
            self.eval_options.batch_size
            if isinstance(self.eval_options.batch_size, list)
            else [self.eval_options.batch_size]
        )

        param_combinations = list(itertools.product(pop_ratios, cost_weights, batch_sizes))
        is_sweep = len(param_combinations) > 1

        eval_inputs = self._prepare_eval_inputs()

        main_run_dir = self.main_run_dir
        main_run_dir.mkdir(parents=True, exist_ok=True)

        if is_sweep:
            self.console.print(
                f"Starting parameter sweep with {len(param_combinations)} combinations."
                f"Results will be in [bold]{main_run_dir}[/bold]"
            )

        run_dirs_for_report: list[str] = []
        all_sweep_results: list[dict] = []
        representative_accuracy_results: list[dict] | None = None
        representative_accuracy_metrics: dict[str, Any] | None = None
        representative_accuracy_count: int = -1
        optimal_heuristic_scalars_logged = False

        for i, (pr, cw, bs) in enumerate(param_combinations):
            run_dir = main_run_dir
            run_name = f"pr_{pr}_cw_{cw}_bs_{bs}".replace("inf", "Infinity")
            if is_sweep:
                run_dir = main_run_dir / run_name
            run_dirs_for_report.append(str(run_dir))

            am = ArtifactManager(run_dir, self.logger, self.step, log_namespace=run_name)

            current_eval_opts = self.eval_options.model_copy(
                update={"pop_ratio": pr, "cost_weight": cw, "batch_size": bs}
            )
            is_representative_run = i == 0
            trace_budget = current_eval_opts.max_expansion_plots if is_representative_run else 0

            config = {
                "puzzle_options": self.puzzle_opts.model_dump(),
                self.search_model_name: self.search_model.__class__.__name__,
                f"{self.search_model_name}_metadata": model_metadata,
                **model_summary,
                "eval_options": current_eval_opts.model_dump(),
                "node_metric_label": self.node_metric_label,
            }

            if self.benchmark is not None:
                config["benchmark"] = {
                    "name": self.benchmark_name,
                    "total_available_samples": self._benchmark_total_samples,
                    "selected_sample_ids": list(self._selected_benchmark_ids or []),
                    "sample_limit": self.benchmark_sample_limit,
                }

            if is_sweep:
                self.console.rule(
                    f"[bold cyan]Run {i + 1}/{len(param_combinations)}: pr={pr}, cw={cw}, bs={bs}[/bold cyan]"
                )

            config_title = f"{self.run_label.replace('_', ' ').title()} Evaluation Configuration"
            print_config(config_title, enrich_config(config))

            warmup_inputs = None
            if eval_inputs:
                warmup_identifier = eval_inputs[0]
                if self.benchmark is not None:
                    warmup_sample = self.benchmark.get_sample(warmup_identifier)
                    warmup_inputs = (warmup_sample.solve_config, warmup_sample.state)
                else:
                    warmup_inputs = self.puzzle.get_inits(
                        jax.random.PRNGKey(int(warmup_identifier))
                    )
            spec = SearchBuildSpec(
                pop_ratio=pr,
                cost_weight=cw,
                bound_step=current_eval_opts.bound_step,
                max_path_len=current_eval_opts.max_path_len,
                show_compile_time=current_eval_opts.show_compile_time,
                warmup_inputs=warmup_inputs,
                emit_workload_signature=current_eval_opts.emit_workload_signature,
            )
            search_fn = self.search_builder_fn(
                self.puzzle,
                self.search_model,
                bs,
                self.eval_options.get_max_node_size(bs),
                spec,
            )

            results = self._run_evaluation(
                search_fn=search_fn,
                puzzle=self.puzzle,
                eval_inputs=eval_inputs,
                expansion_trace_budget=trace_budget,
            )
            for r in results:
                r["pop_ratio"] = pr
                r["cost_weight"] = cw
                r["batch_size"] = bs
            all_sweep_results.extend(results)

            # Calculate and store heuristic metrics
            heuristic_metrics = calculate_heuristic_metrics(results)
            if heuristic_metrics:
                config["heuristic_metrics"] = heuristic_metrics

            if self.benchmark is not None:
                benchmark_metrics = calculate_benchmark_metrics(results)
                if benchmark_metrics:
                    config["benchmark_metrics"] = benchmark_metrics

                    # Log metrics to artifact manager
                    for metric_key in (
                        "avg_optimal_cost",
                        "avg_path_cost",
                        "avg_cost_gap",
                        "avg_optimal_actions",
                        "avg_path_actions",
                        "avg_action_gap",
                        "exact_optimal_path_rate",
                    ):
                        if metric_key in benchmark_metrics:
                            am.log_scalar(f"benchmark/{metric_key}", benchmark_metrics[metric_key])

            if current_eval_opts.emit_workload_signature:
                sig_records = [
                    {k: v for k, v in r.items() if str(k).startswith("xtr_")} for r in results
                ]
                with open(run_dir / "workload_signature.json", "w", encoding="utf-8") as f:
                    json.dump({"records": sig_records}, f, indent=2)

            am.save_config(config)
            am.save_results(results)
            am.save_path_states(results)

            solved_df = pd.DataFrame([r for r in results if r["solved"]])
            # Log final success rate based on results
            total = len(results)
            final_success_rate = (len(solved_df) / total) * 100 if total > 0 else 0.0
            am.log_scalar("success_rate", final_success_rate)
            if not is_sweep:
                self.console.print(create_summary_panel(results, heuristic_metrics))

            if not solved_df.empty:
                am.log_scalar("time_to_solve", solved_df["search_time_s"].mean())
                am.log_scalar("nodes_generated", solved_df["nodes_generated"].mean())
                am.log_scalar("path_cost", solved_df["path_cost"].mean())

            if heuristic_metrics:
                has_optimal = bool(heuristic_metrics.get("has_optimal_path_used"))
                if has_optimal:
                    if not optimal_heuristic_scalars_logged and self.logger:
                        for metric_key in _HEURISTIC_SCALAR_KEYS:
                            if metric_key in heuristic_metrics:
                                self.logger.log_scalar(
                                    f"Comparison/heuristic_{metric_key}",
                                    float(heuristic_metrics[metric_key]),
                                    self.step,
                                )
                        optimal_heuristic_scalars_logged = True
                else:
                    for metric_key in _HEURISTIC_SCALAR_KEYS:
                        if metric_key in heuristic_metrics:
                            am.log_scalar(
                                f"heuristic_{metric_key}",
                                float(heuristic_metrics[metric_key]),
                            )

                results_for_accuracy = (
                    results
                    if has_optimal or current_eval_opts.plot_unsolved
                    else [r for r in results if r["solved"]]
                )
                metric_count = int(heuristic_metrics.get("count", 0))
                if has_optimal:
                    if representative_accuracy_results is None:
                        representative_accuracy_results = results_for_accuracy
                        representative_accuracy_metrics = heuristic_metrics
                        representative_accuracy_count = metric_count
                elif metric_count > representative_accuracy_count:
                    representative_accuracy_results = results_for_accuracy
                    representative_accuracy_metrics = heuristic_metrics
                    representative_accuracy_count = metric_count

            if is_representative_run and current_eval_opts.max_expansion_plots > 0:
                results_for_expansion = (
                    results
                    if current_eval_opts.plot_unsolved
                    else [r for r in results if r["solved"]]
                )
                _plot_per_seed_expansion(
                    results=results_for_expansion,
                    max_plots=current_eval_opts.max_expansion_plots,
                    scatter_max_points=current_eval_opts.scatter_max_points,
                    max_node_size=current_eval_opts.max_node_size,
                    output_dir=main_run_dir,
                )

        uses_optimal_paths = any(
            bool(r.get("used_optimal_path_for_analysis")) for r in all_sweep_results
        )
        if not uses_optimal_paths:
            harvested = harvest_search_results_to_cache(
                self.puzzle,
                all_sweep_results,
                benchmark_name=self.benchmark_name,
            )
            if harvested is not None:
                self.console.print(
                    f"Updated search_harvested eval cache ({harvested.puzzle_key}): "
                    f"{int(harvested.distances.shape[0])} states, fp={harvested.fingerprint}"
                )

        if is_sweep:
            self.console.rule(
                "[bold green]Sweep Complete. Generating Comparison Report.[/bold green]"
            )
        accuracy_report = None
        if representative_accuracy_results and representative_accuracy_metrics:
            accuracy_source_tier = (
                "benchmark_optimal"
                if representative_accuracy_metrics.get("has_optimal_path_used")
                else "search_harvested"
            )
            accuracy_report = AccuracyReportInput(
                results=representative_accuracy_results,
                metrics=representative_accuracy_metrics,
                source_tier=accuracy_source_tier,
            )
        comparison_generator = ComparisonGenerator(
            run_dirs=run_dirs_for_report,
            output_dir=main_run_dir,
            scatter_max_points=self.eval_options.scatter_max_points,
            logger=self.logger,
            step=self.step,
            accuracy_report=accuracy_report,
        )
        comparison_generator.generate_report()
        if is_sweep:
            self.console.print(f"Comparison report saved in [bold]{main_run_dir}[/bold]")

    def _prepare_eval_inputs(self) -> List[int]:
        if self.benchmark is None:
            limit = self.eval_options.num_eval
            if limit < 0:
                raise ValueError("num_eval must be non-negative when no benchmark is provided")
            return list(range(limit))

        available_ids = list(self.benchmark.sample_ids())
        if not available_ids:
            raise ValueError(f"Benchmark '{self.benchmark_name}' provided no sample ids.")

        self._benchmark_total_samples = len(available_ids)

        if self.benchmark_sample_ids is not None:
            selected = [
                sample_id for sample_id in self.benchmark_sample_ids if sample_id in available_ids
            ]
            if not selected:
                raise ValueError(
                    "None of the provided sample IDs were found in the benchmark dataset."
                )
        else:
            limit = self.benchmark_sample_limit
            if limit is None or limit < 0:
                limit = self.eval_options.num_eval

            if limit is None or limit < 0:
                selected = available_ids
            else:
                selected = available_ids[: min(limit, len(available_ids))]

        self._selected_benchmark_ids = selected
        return selected

    def _evaluate_single_sample(
        self,
        identifier: int,
        search_fn,
        heuristic_model,
        qfunction_model,
        collect_expansion_trace: bool,
    ) -> tuple[dict, Optional[dict]]:
        benchmark_sample = None
        if self.benchmark is not None:
            sample_id = identifier
            benchmark_sample = self.benchmark.get_sample(sample_id)
            solve_config = benchmark_sample.solve_config
            state = benchmark_sample.state
            run_identifier = sample_id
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
            outcome = with_solution_path(
                outcome,
                search_result,
                puzzle=self.puzzle,
                solve_config=solve_config,
                initial_state=state,
                heuristic=heuristic_model,
                qfunction=qfunction_model,
                benchmark=self.benchmark,
                benchmark_sample=benchmark_sample,
            )

        result_item = build_evaluation_result_item(
            run_identifier=run_identifier,
            outcome=outcome,
            node_metric_label=self.node_metric_label,
            search_time_s=search_time,
            benchmark_sample=benchmark_sample if self.benchmark is not None else None,
        )

        deferred_payload = build_deferred_payload(
            result_item=result_item,
            outcome=outcome,
            solve_config=solve_config,
            initial_state=state,
            benchmark_sample=benchmark_sample,
        )

        if collect_expansion_trace and (self.eval_options.plot_unsolved or outcome.solved):
            attach_expansion_analysis(result_item, search_result)

        return result_item, deferred_payload

    def _finalize_deferred_results(
        self,
        deferred_payloads: list[dict],
        heuristic_model,
        qfunction_model,
    ) -> None:
        batched_payloads = []
        batched_costs = []
        batched_dists = []
        batched_lengths = []
        batched_path_costs = []
        max_len = 0

        verify_jobs = []
        for idx, payload in enumerate(deferred_payloads):
            result_item = payload["result_item"]
            path_steps = payload.get("path_steps")
            states = payload.get("states") or []
            actual_actions = payload.get("actual_actions") or []
            verification = payload.get("benchmark_verification")

            if isinstance(verification, BenchmarkVerification):
                apply_benchmark_verification(result_item, verification)
            elif payload.get("path_action_strings") is not None:
                result_item["path_action_strings"] = payload.get("path_action_strings")

            if (
                self.benchmark is not None
                and states
                and hasattr(self.benchmark, "verify_solution")
                and verification is None
                and result_item.get("matches_optimal_path") is None
            ):
                action_strings = result_item.get("path_action_strings")
                if action_strings is None and path_steps and actual_actions:
                    action_strings = build_benchmark_action_strings(
                        puzzle=self.puzzle,
                        actual_actions=actual_actions,
                    )
                    if action_strings is not None:
                        result_item["path_action_strings"] = action_strings
                verify_jobs.append(
                    (
                        idx,
                        payload.get("benchmark_sample"),
                        states,
                        action_strings,
                    )
                )

        for payload in deferred_payloads:
            result_item = payload["result_item"]
            path_steps = payload.get("path_steps")
            states = payload.get("states") or []
            if path_steps and states and not result_item.get("path_analysis"):
                # build_deferred_payload always sets path_costs/dists/len alongside path_steps.
                costs = payload["path_costs"]
                dists = payload["path_dists"]
                length = payload["path_len"]
                if length == 0:
                    continue
                payload["_batch_index"] = len(batched_payloads)
                batched_payloads.append(payload)
                batched_costs.append(costs)
                batched_dists.append(dists)
                batched_lengths.append(length)
                batched_path_costs.append(float(costs[-1]))
                if length > max_len:
                    max_len = length

        verify_results = {}
        if verify_jobs:
            max_workers = min(32, len(verify_jobs), max(1, os.cpu_count() or 1))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(
                        verify_benchmark_path,
                        benchmark=self.benchmark,
                        puzzle=self.puzzle,
                        benchmark_sample=sample,
                        states=states,
                        actual_actions=None,
                        path_action_strings=actions,
                    ): idx
                    for idx, sample, states, actions in verify_jobs
                }
                for future in concurrent.futures.as_completed(future_map):
                    idx = future_map[future]
                    try:
                        verify_results[idx] = future.result()
                    except Exception as exc:  # noqa: BLE001
                        verify_results[idx] = benchmark_verification_from_exception(exc)

        batched_actual = None
        batched_estimated = None
        batched_valid = None
        padded_costs = None
        padded_dists = None
        if batched_payloads:
            padded_costs = np.full((len(batched_payloads), max_len), 0.0, dtype=np.float32)
            padded_dists = np.full((len(batched_payloads), max_len), np.inf, dtype=np.float32)
            for i, (costs, dists, length) in enumerate(
                zip(batched_costs, batched_dists, batched_lengths)
            ):
                padded_costs[i, :length] = np.asarray(costs, dtype=np.float32)
                padded_dists[i, :length] = np.asarray(dists, dtype=np.float32)
                if length < max_len:
                    padded_costs[i, length:] = padded_costs[i, length - 1]

        finalize_bar = trange(
            len(deferred_payloads),
            desc="Finalizing Results",
        )
        for idx in finalize_bar:
            payload = deferred_payloads[idx]
            result_item = payload["result_item"]
            path_steps = payload.get("path_steps")
            states = payload.get("states") or []
            actual_actions = payload.get("actual_actions") or []
            benchmark_sample = payload.get("benchmark_sample")
            solve_config = payload.get("solve_config")
            initial_state = payload.get("initial_state")

            if path_steps and states and not result_item.get("path_analysis"):
                batch_index = payload.get("_batch_index")
                if batched_actual is None and batched_payloads:
                    actual_arr, estimated_arr, valid_mask = _bulk_actual_estimated_batch(
                        jnp.asarray(padded_costs),
                        jnp.asarray(padded_dists),
                        jnp.asarray(batched_path_costs, dtype=jnp.float32),
                    )
                    batched_actual = np.asarray(actual_arr)
                    batched_estimated = np.asarray(estimated_arr)
                    batched_valid = np.asarray(valid_mask)

                assert batched_actual is not None
                assert batched_estimated is not None
                assert batched_valid is not None
                length = batched_lengths[batch_index]
                actual_np = batched_actual[batch_index, :length]
                estimated_np = batched_estimated[batch_index, :length]
                valid_np = batched_valid[batch_index, :length]
                actual_dists = [float(v) for v in actual_np[valid_np]]
                estimated_dists = [float(v) for v in estimated_np[valid_np]]
                path_remaining_costs = [float(v) for v in actual_np]
                states_concat = payload.get("states_concat") or xnp.concatenate(states)

                result_item["path_analysis"] = {
                    "actual": actual_dists,
                    "estimated": estimated_dists,
                    "path_remaining_costs": path_remaining_costs,
                    "states": states_concat,
                    "actions": actual_actions,
                    "solve_config": solve_config,
                }

            if result_item.get("matches_optimal_path") is None:
                if (
                    payload.get("verify_result") is not None
                    or payload.get("verify_error") is not None
                ):
                    result_item["matches_optimal_path"] = payload.get("verify_result")
                    if payload.get("verify_error") is not None:
                        result_item["benchmark_verification_error"] = payload.get("verify_error")
                else:
                    verify_result = verify_results.get(idx)
                    if isinstance(verify_result, BenchmarkVerification):
                        apply_benchmark_verification(result_item, verify_result)

            if self.benchmark is not None and solve_config is not None:
                optimal_sequence = result_item.get("benchmark_optimal_action_sequence")
                if optimal_sequence is None and benchmark_sample is not None:
                    optimal_sequence = getattr(benchmark_sample, "optimal_action_sequence", None)

                optimal_path = None
                if benchmark_sample is not None:
                    optimal_path = getattr(benchmark_sample, "optimal_path", None)

                if optimal_sequence or optimal_path:
                    optimal_analysis = extract_heuristic_accuracy_data(
                        puzzle=self.puzzle,
                        solve_config=solve_config,
                        initial_state=initial_state,
                        action_sequence=optimal_sequence,
                        path_states=optimal_path,
                        heuristic_model=heuristic_model,
                        qfunction_model=qfunction_model,
                    )
                    if optimal_analysis:
                        optimal_analysis["solve_config"] = solve_config
                        result_item["path_analysis"] = optimal_analysis
                        result_item["used_optimal_path_for_analysis"] = True

    def _run_evaluation(
        self,
        search_fn,
        puzzle: Puzzle,
        eval_inputs: List[int],
        *,
        expansion_trace_budget: int = 0,
    ) -> list[dict]:
        num_puzzles = len(eval_inputs)
        results = []
        deferred_payloads = []

        # An expansion trace costs O(expanded nodes) host memory per sample and
        # only the first `max_expansion_plots` plotted samples of the representative
        # configuration ever consume one; retaining traces otherwise OOMs long sweeps.
        remaining_trace_budget = max(0, int(expansion_trace_budget))

        pbar = trange(
            num_puzzles,
            desc="Running Evaluations",
        )

        heuristic_model = self.search_model if isinstance(self.search_model, Heuristic) else None
        qfunction_model = self.search_model if isinstance(self.search_model, QFunction) else None

        for i in pbar:
            identifier = eval_inputs[i]

            result_item, deferred_payload = self._evaluate_single_sample(
                identifier=identifier,
                search_fn=search_fn,
                heuristic_model=heuristic_model,
                qfunction_model=qfunction_model,
                collect_expansion_trace=remaining_trace_budget > 0,
            )
            if result_item["expansion_analysis"] is not None:
                remaining_trace_budget -= 1

            results.append(result_item)
            if deferred_payload is not None:
                deferred_payloads.append(deferred_payload)

            solved_results = [r for r in results if r["solved"]]
            num_solved = len(solved_results)
            total_completed = i + 1
            success_rate = (num_solved / total_completed) * 100

            optimal_reference_results = [
                r for r in solved_results if r.get("matches_optimal_path") is not None
            ]
            optimal_hits = [r for r in optimal_reference_results if r["matches_optimal_path"]]
            optimal_rate = (
                (len(optimal_hits) / len(optimal_reference_results)) * 100
                if optimal_reference_results
                else None
            )

            success_key = (
                "Success Rate/Optimal Rate" if optimal_rate is not None else "Success Rate"
            )
            if optimal_rate is not None:
                rate_label = f"{success_rate:.2f}%/{optimal_rate:.2f}%"
            else:
                rate_label = f"{success_rate:.2f}%"

            pbar_desc_dict = {success_key: rate_label}
            if num_solved > 0:
                avg_time = sum(r["search_time_s"] for r in solved_results) / num_solved
                avg_nodes = sum(r["nodes_generated"] for r in solved_results) / num_solved
                path_costs = [
                    r["path_cost"] for r in solved_results if r.get("path_cost") is not None
                ]
                avg_path_cost = None
                if path_costs:
                    avg_path_cost = sum(path_costs) / len(path_costs)
                pbar_desc_dict.update(
                    {
                        "Avg Time (Solved)": f"{avg_time:.2f}s",
                        f"Avg {self.node_metric_label} (Solved)": f"{human_format(avg_nodes)}",
                    }
                )
                solved_with_optimal_cost = [
                    r
                    for r in solved_results
                    if r.get("benchmark_has_optimal_action_sequence")
                    and r.get("benchmark_optimal_path_cost") is not None
                    and r.get("path_cost") is not None
                ]
                optimal_costs = [r["benchmark_optimal_path_cost"] for r in solved_with_optimal_cost]
                has_optimal_cost_info = bool(solved_with_optimal_cost)
                cost_key = "Avg Cost/Optimal Cost" if has_optimal_cost_info else "Avg Cost"
                if avg_path_cost is not None:
                    cost_label = f"{avg_path_cost:.2f}"
                    if has_optimal_cost_info:
                        avg_optimal_cost = sum(optimal_costs) / len(optimal_costs)
                        delta = avg_path_cost - avg_optimal_cost
                        cost_label = f"{avg_path_cost:.2f}/{avg_optimal_cost:.2f} ({delta:+.2f})"
                    pbar_desc_dict[cost_key] = cost_label
            pbar.set_description("Evaluating", desc_dict=pbar_desc_dict)

            # Early stopping logic
            if (
                self.eval_options.use_early_stopping
                and (i + 1) >= self.eval_options.early_stop_patience
            ):
                current_success_rate = num_solved / (i + 1)
                if current_success_rate < self.eval_options.early_stop_threshold:
                    self.console.print(
                        f"[bold yellow]Early stopping triggered![/bold yellow] "
                        f"Success rate ({current_success_rate:.2%}) below threshold "
                        f"({self.eval_options.early_stop_threshold:.2%}) after {i + 1} samples."
                    )
                    break

        if deferred_payloads:
            self._finalize_deferred_results(
                deferred_payloads,
                heuristic_model=heuristic_model,
                qfunction_model=qfunction_model,
            )

        return results


def run_evaluation_sweep(
    puzzle: Puzzle,
    puzzle_name: str,
    search_model: Union[Heuristic, QFunction],
    search_model_name: str,
    search_builder_fn: Callable,
    eval_options: EvalOptions,
    puzzle_opts: PuzzleOptions,
    run_label: Optional[str] = None,
    output_dir: Optional[Path] = None,
    logger: Optional[BaseLogger] = None,
    step: int = 0,
    **kwargs,
):
    runner = EvaluationRunner(
        puzzle=puzzle,
        puzzle_name=puzzle_name,
        search_model=search_model,
        search_model_name=search_model_name,
        run_label=run_label,
        search_builder_fn=search_builder_fn,
        eval_options=eval_options,
        puzzle_opts=puzzle_opts,
        output_dir=output_dir,
        logger=logger,
        step=step,
        **kwargs,
    )

    with tee_console(runner.log_path):
        config_title_label = run_label if run_label else search_model_name
        config_title = f"{config_title_label.replace('_', ' ').title()} Evaluation Configuration"
        model_metadata, model_summary = _model_observability_fields(search_model)
        print_config(
            config_title,
            enrich_config(
                {
                    "puzzle_options": puzzle_opts.model_dump(),
                    search_model_name: search_model.__class__.__name__,
                    f"{search_model_name}_metadata": model_metadata,
                    **model_summary,
                    "eval_options": eval_options.model_dump(),
                }
            ),
        )
        runner.run()
