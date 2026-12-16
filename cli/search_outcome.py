"""Runner-facing search outcome normalisation.

This module owns the outcome seam between CLI runners and algorithm-specific
search result implementations. Runners ask for solved / generated / cost /
trace / verification facts here instead of branching on Stars, Beam,
Bidirectional, or Iterative Deepening result internals.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Mapping

import jax
import numpy as np
from puxle.benchmark import BenchmarkSample

from helpers.metrics import is_result_optimal
from helpers.path_steps import PathStep, build_path_steps_from_trace
from helpers.xtructure_signature import as_float, as_int, extract_xtructure_signature
from JAxtar.solution_trace import SearchAlgorithmResult

from .verification import BenchmarkVerification, verify_benchmark_path


@dataclass(frozen=True)
class SearchOutcome:
    """Normalised facts a runner needs after one search invocation."""

    solved: bool
    generated_size: int
    solved_cost: float | None
    workload_signature: Mapping[str, Any]
    path_steps: tuple[PathStep, ...] = ()
    benchmark_verification: BenchmarkVerification | None = None

    @property
    def path_cost(self) -> float:
        if self.path_steps:
            return float(self.path_steps[-1].cost)
        if self.solved_cost is not None:
            return float(self.solved_cost)
        return 0.0

    @property
    def path_states(self) -> list[Any]:
        return [step.state for step in self.path_steps]

    @property
    def path_costs(self) -> list[float]:
        return [float(step.cost) for step in self.path_steps]

    @property
    def path_dists(self) -> list[float]:
        return [float(step.dist) if step.dist is not None else np.inf for step in self.path_steps]

    @property
    def path_actions(self) -> list[int]:
        return [int(step.action) for step in self.path_steps[:-1] if step.action is not None]

    @property
    def solution_state(self) -> Any | None:
        if not self.path_steps:
            return None
        return self.path_steps[-1].state


def measure_search(search_fn: Any, *args: Any) -> tuple[Any, float]:
    """Return the search result and elapsed seconds until its solved flag is ready."""
    start_time = time.perf_counter()
    search_result = search_fn(*args)
    search_result.solved.block_until_ready()
    return search_result, time.perf_counter() - start_time


def normalise_search_result(
    search_result: SearchAlgorithmResult,
    *,
    emit_workload_signature: bool = False,
) -> SearchOutcome:
    """Extract cheap runner facts while hiding Result implementation variants."""
    solved = bool(jax.device_get(search_result.solved))
    return SearchOutcome(
        solved=solved,
        generated_size=as_int(search_result.generated_size),
        solved_cost=as_float(search_result.solved_cost) if solved else None,
        workload_signature=(
            extract_xtructure_signature(search_result) if emit_workload_signature else {}
        ),
    )


def with_solution_path(
    outcome: SearchOutcome,
    search_result: SearchAlgorithmResult,
    *,
    puzzle: Any,
    solve_config: Any,
    initial_state: Any,
    heuristic: Any | None = None,
    qfunction: Any | None = None,
    benchmark: Any | None = None,
    benchmark_sample: Any | None = None,
) -> SearchOutcome:
    """Attach Solution Trace, Path Step, and optional Benchmark Verification facts."""
    if not outcome.solved:
        return replace(outcome, path_steps=())

    solution_trace = search_result.to_solution_trace(puzzle=puzzle)
    path_steps = tuple(
        build_path_steps_from_trace(
            puzzle=puzzle,
            solve_config=solve_config,
            initial_state=initial_state,
            solution_trace=solution_trace,
            heuristic=heuristic,
            q_fn=qfunction,
        )
    )
    states = [step.state for step in path_steps]
    actions = [int(step.action) for step in path_steps[:-1] if step.action is not None]
    verification = None
    if benchmark is not None:
        verification = verify_benchmark_path(
            benchmark=benchmark,
            puzzle=puzzle,
            benchmark_sample=benchmark_sample,
            states=states,
            actual_actions=actions,
        )
    return replace(
        outcome,
        path_steps=path_steps,
        benchmark_verification=verification,
    )


def _extract_benchmark_optimal_cost(benchmark_sample: BenchmarkSample | None) -> float | None:
    if benchmark_sample is None or benchmark_sample.optimal_path_costs is None:
        return None
    return float(benchmark_sample.optimal_path_costs)


def build_evaluation_result_item(
    *,
    run_identifier: int,
    outcome: SearchOutcome,
    search_time_s: float = 0.0,
    benchmark_sample: Any | None = None,
) -> dict[str, Any]:
    """Build a primitive-scalar per-sample row for ``results.csv``."""
    optimal_cost = _extract_benchmark_optimal_cost(benchmark_sample)
    verification = outcome.benchmark_verification
    matches_optimal_path = verification.matches_optimal_path if verification is not None else None
    verification_error = (
        verification.benchmark_verification_error if verification is not None else None
    )

    path_cost: float | None = outcome.path_cost if outcome.solved else None
    cost_gap: float | None = (
        float(path_cost) - optimal_cost
        if path_cost is not None and optimal_cost is not None
        else None
    )
    optimal = is_result_optimal(
        solved=outcome.solved,
        path_cost=path_cost,
        benchmark_optimal_path_cost=optimal_cost,
        matches_optimal_path=matches_optimal_path,
        benchmark_verification_error=verification_error,
    )
    path_actions_str = (
        " ".join(str(action) for action in outcome.path_actions) if outcome.path_steps else None
    )

    result_item: dict[str, Any] = {
        "seed": run_identifier,
        "solved": outcome.solved,
        "search_time_s": float(search_time_s),
        "nodes_generated": int(outcome.generated_size),
        "path_cost": path_cost,
        "path_action_count": max(0, len(outcome.path_steps) - 1) if outcome.path_steps else None,
        "benchmark_optimal_path_cost": optimal_cost,
        "matches_optimal_path": matches_optimal_path,
        "cost_gap": cost_gap,
        "is_optimal": optimal,
        "benchmark_verification_error": verification_error,
        "path_actions": path_actions_str,
    }
    if outcome.workload_signature:
        result_item.update(outcome.workload_signature)
    return result_item
