"""Evaluation Engine v3 (Stages 1-3), CLI boundary validators, search outcomes, and path steps.

Author: tinker495.
Verifies hand-computed Stage 1 accuracy metrics (including NaN-stable consistency violation
and workload-scope boundaries), ModelAccuracyEvaluator valid-action masking for NeuralQFunction,
Stage 2 SearchSweepEvaluator (expansion_margin collapse, early stopping, GPU-eligible rep),
Stage 3 EvalReporter/write_eval_unit/load_eval_unit/compare_eval_units (schema_version=3 strict
JSON, CSV whitelist + xtr_*, legacy/recursive rejection, 3-file compare report), CLI option
boundary guards, search outcome normalisation, benchmark verification, and path-step materialisation.
"""

from __future__ import annotations

import dataclasses
import json
import math
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import pandas as pd
import pytest
from puxle import SlidePuzzle
from rich.console import Console

from cli.evaluation_runner import SearchSweepEvaluator
from cli.options import (
    BenchmarkArgs,
    EvalArgs,
    HeuristicTrainArgs,
    SearchArgs,
    SearchModelArgs,
    resolve_benchmark,
    resolve_eval,
    resolve_model_ref,
    resolve_puzzle,
    resolve_search,
    resolve_search_model,
    resolve_train,
    resolve_train_model,
)
from cli.search_outcome import (
    build_evaluation_result_item,
    normalise_search_result,
    with_solution_path,
)
from cli.verification import build_benchmark_action_strings, verify_benchmark_path
from config.puzzle_registry import puzzle_bundles
from config.pydantic_models import EvalOptions, PuzzleOptions
from helpers.eval_accuracy import ModelAccuracyEvaluator
from helpers.eval_reporter import (
    EvalReporter,
    compare_eval_units,
    load_eval_unit,
    write_eval_unit,
)
from helpers.eval_set import DistanceEvalSet
from helpers.metrics import (
    EDGE_DST_GOAL,
    EDGE_DST_NONE,
    EVAL_UNIT_SCHEMA_VERSION,
    AccuracyReport,
    SearchConfigSummary,
    SearchSweepReport,
    classify_workload_scope,
    compute_distance_accuracy_metrics,
)
from helpers.path_steps import build_path_steps_from_trace
from JAxtar.solution_trace import SolutionTrace
from tests.conftest import MicroGraphPuzzle, make_tiny_neural_qfunction

matplotlib.use("Agg")


# Author: tinker495.
# Every Stage 1 accuracy metric in helpers/metrics.py must match closed-form hand-computed
# ground truth, keep consistency_violation index alignment stable when NaN rows are present,
# and classify workload scope precisely at the 128/129 and 1023/1024 boundaries.
def test_stage1_metrics_hand_computed_consistency_and_workload_scope() -> None:
    # Uncompacted 5-row vector with row 1 = NaN (must NOT shift indices for rows 2, 3, 4!).
    # Valid rows: idx 0 (y=1, p=1), idx 2 (y=2, p=3), idx 3 (y=3, p=2), idx 4 (y=4, p=6).
    y_true = np.array([1.0, np.nan, 2.0, 3.0, 4.0], dtype=np.float64)
    y_pred = np.array([1.0, 999.0, 3.0, 2.0, 6.0], dtype=np.float64)
    # Edges:
    #   idx 0 -> GOAL (dst=-2, cost=1.0): max(0, 1.0 - 0.0 - 1.0) = 0.0
    #   idx 1 -> idx 0 (invalid row 1, excluded)
    #   idx 2 -> idx 0 (dst=0, cost=1.0): max(0, 3.0 - 1.0 - 1.0) = 1.0
    #   idx 3 -> idx 1 (dst=1 is NaN, excluded!)
    #   idx 4 -> idx 3 (dst=3, cost=1.0): max(0, 6.0 - 2.0 - 1.0) = 3.0
    # Included edges: {0, 2, 4} -> violations = [0.0, 1.0, 3.0] -> mean = 4.0 / 3.0!
    edge_dst = np.array([EDGE_DST_GOAL, 0, 0, 1, 3], dtype=np.int64)
    edge_cost = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    metrics = compute_distance_accuracy_metrics(
        y_true,
        y_pred,
        edge_dst_idx=edge_dst,
        edge_step_cost=edge_cost,
        q_action_regret=0.35,
    )
    assert metrics is not None

    # Closed-form checks over yt=[1,2,3,4], yp=[1,3,2,6], diff=[0,1,-1,2]:
    assert metrics["mae"] == pytest.approx((0.0 + 1.0 + 1.0 + 2.0) / 4.0, abs=1e-12)
    assert metrics["bias"] == pytest.approx((0.0 + 1.0 - 1.0 + 2.0) / 4.0, abs=1e-12)
    assert metrics["overest_rate"] == pytest.approx(2.0 / 4.0, abs=1e-12)
    assert metrics["overest_p95"] == pytest.approx(
        np.quantile([0.0, 1.0, 0.0, 2.0], 0.95), abs=1e-12
    )
    # Ranks: yt=(1,2,3,4), yp=(1,3,2,4) -> cov/std = 1 - 6*(0+1+1+0)/(4*15) = 0.8.
    assert metrics["spearman"] == pytest.approx(0.8, abs=1e-12)
    # ss_tot = (-1.5)^2+(-0.5)^2+(0.5)^2+(1.5)^2 = 5.0; ss_res = 0+1+1+4 = 6.0 -> R^2 = -0.2.
    assert metrics["r_squared"] == pytest.approx(1.0 - 6.0 / 5.0, abs=1e-12)
    # CCC: mean_t=2.5, mean_p=3.0, var_t=1.25, var_p=3.5, cov(t,p)=1.75 -> 2*1.75/(1.25+3.5+0.25)=0.7.
    assert metrics["ccc"] == pytest.approx(0.7, abs=1e-12)
    assert metrics["consistency_violation"] == pytest.approx(4.0 / 3.0, abs=1e-12)
    assert metrics["q_action_regret"] == pytest.approx(0.35, abs=1e-12)

    # Boundary workload scope classification at 128/129 and 1023/1024.
    assert classify_workload_scope(128) == "smoke"
    assert classify_workload_scope(129) == "below_gpu_floor"
    assert classify_workload_scope(1023) == "below_gpu_floor"
    assert classify_workload_scope(1024) == "gpu_workload"


# Author: tinker495.
# Stage 1 ModelAccuracyEvaluator for NeuralQFunction must mask illegal actions before taking
# min_a Q(s, a) and computing q_action_regret, even when an illegal action predicts a much
# lower Q value than every legal action.
def test_stage1_model_accuracy_evaluator_masks_invalid_q_actions() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        sp = SlidePuzzle(size=3)
        q_model = make_tiny_neural_qfunction(sp)
        sc = sp.get_solve_config()
        # Blank at index 0 (top-left corner): actions moving blank up or left are illegal!
        corner_state = sp.State.from_unpacked(
            board=jnp.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=jnp.uint8)
        )
        _, costs = sp.get_neighbours(sc, corner_state)
        costs_np = np.asarray(costs)
        valid_actions = np.flatnonzero(np.isfinite(costs_np))
        invalid_actions = np.flatnonzero(~np.isfinite(costs_np))
        assert valid_actions.size >= 2 and invalid_actions.size >= 1

        chosen_valid = int(valid_actions[1])
        best_valid = int(valid_actions[0])
        bad_invalid = int(invalid_actions[0])

        eval_set = DistanceEvalSet(
            solve_configs=jax.tree.map(lambda x: jnp.stack([x]), sc),
            states=jax.tree.map(lambda x: jnp.stack([x]), corner_state),
            distances=np.array([4.0], dtype=np.float32),
            edge_dst_idx=np.array([EDGE_DST_NONE], dtype=np.int32),
            edge_step_cost=np.array([np.nan], dtype=np.float32),
            edge_action=np.array([chosen_valid], dtype=np.int32),
            source_tier="trajectory_upper_bound",
            num_paths=1,
            puzzle_key="n-puzzle-3",
        )
        evaluator = ModelAccuracyEvaluator(q_model, eval_set, batch_size=4)

        # Inject controlled Q predictions: illegal action predicts -100.0 (must be masked!),
        # best legal action predicts 3.0, chosen legal action predicts 4.5 -> d_hat=3.0, regret=1.5.
        fake_q = np.full((1, sp.action_size), 10.0, dtype=np.float32)
        fake_q[0, bad_invalid] = -100.0
        fake_q[0, best_valid] = 3.0
        fake_q[0, chosen_valid] = 4.5
        evaluator._predict = lambda _params: jnp.asarray(fake_q)

        report = evaluator.evaluate(q_model.params)
        assert report.y_pred[0] == pytest.approx(3.0, abs=1e-6)
        assert report.metrics["mae"] == pytest.approx(1.0, abs=1e-6)
        assert report.metrics["q_action_regret"] == pytest.approx(1.5, abs=1e-6)


# Author: tinker495.
# Stage 2 SearchSweepEvaluator must collapse expansion_margin to ['inf'] when
# uses_expansion_margin=False, stop early once patience & threshold trigger, and select
# the first GPU-workload-eligible config (>= 1024) as representative over earlier smoke configs.
def test_stage2_search_sweep_evaluator_margin_collapse_early_stop_and_gpu_rep() -> None:
    puzzle = MicroGraphPuzzle(
        num_nodes=3, edges=[(0, 1, 1.0), (1, 2, 1.0)], start_node=0, goal_node=2
    )
    seen_specs: list[tuple[int, float]] = []

    def fake_builder(_puzzle, _model, batch_size, _max_nodes, spec):
        seen_specs.append((int(batch_size), float(spec.expansion_margin)))

        def _fake_search(_sc, _st):
            # Always unsolved so early stopping triggers cleanly on patience=2.
            return types.SimpleNamespace(
                solved=jnp.bool_(False),
                generated_size=jnp.int32(5),
                solved_cost=jnp.float32(np.inf),
            )

        return _fake_search

    eval_opts = EvalOptions(
        batch_size=[128, 1024],
        cost_weight=[0.6],
        expansion_margin=[0.0, 2.0],
        max_node_size=2048,
        num_eval=5,
        use_early_stopping=True,
        early_stop_patience=2,
        early_stop_threshold=0.5,
    )
    evaluator = SearchSweepEvaluator(
        puzzle=puzzle,
        puzzle_name="micro",
        search_model=types.SimpleNamespace(),  # type: ignore[arg-type]
        search_model_name="heuristic",
        search_builder_fn=fake_builder,
        eval_options=eval_opts,
        puzzle_opts=PuzzleOptions(puzzle="micro"),
        run_label="id_astar",
        uses_expansion_margin=False,
        console=Console(quiet=True),
    )
    report = evaluator.run()

    # expansion_margin=[0.0, 2.0] must collapse to [inf] -> only 2 batch configs instead of 4.
    assert len(seen_specs) == 2
    assert all(math.isinf(em) for _, em in seen_specs)
    assert [bs for bs, _ in seen_specs] == [128, 1024]

    # Early stopping halted every config after 2 of 5 requested samples.
    assert list(report.summary_df["n_requested"]) == [5, 5]
    assert list(report.summary_df["n_attempted"]) == [2, 2]
    assert list(report.summary_df["early_stopped"]) == [True, True]

    # Representative config must be the GPU-eligible 1024 config, not the earlier 128 smoke config.
    assert report.representative_config["batch_size"] == 1024
    assert report.representative_summary.batch_size == 1024
    assert report.representative_summary.gpu_workload_eligible is True
    assert list(report.summary_df["is_representative"]) == [False, True]


# Author: tinker495.
# Stage 3 EvalReporter/write_eval_unit/load_eval_unit/compare_eval_units must write strict
# schema_version=3 JSON (no NaN/Inf literals), whitelist results.csv columns while retaining
# xtr_* columns, reject legacy or compare directories, and write a 3-file Comparison Report.
def test_stage3_eval_unit_io_schema_v3_and_compare_report(tmp_path: Path) -> None:
    def _make_sweep_report(batch_size: int, xtr_val: int) -> SearchSweepReport:
        cid = f"em_inf_cw_0.6_bs_{batch_size}"
        summary = SearchConfigSummary(
            config_id=cid,
            is_representative=True,
            expansion_margin=float("inf"),
            cost_weight=0.6,
            batch_size=batch_size,
            workload_scope=classify_workload_scope(batch_size),
            gpu_workload_eligible=batch_size >= 1024,
            n_requested=2,
            n_attempted=2,
            n_solved=2,
            early_stopped=False,
            success_rate=1.0,
            nodes_median=100.0,
            nodes_mean=100.0,
            time_s_median=0.1,
            time_s_mean=0.1,
            path_cost=4.0,
        )
        summary_df = pd.DataFrame(
            [summary.to_row_dict(include_optimal=False, include_cost_gap=False)]
        )
        results_df = pd.DataFrame(
            [
                {
                    "config_id": cid,
                    "expansion_margin": float("inf"),
                    "cost_weight": 0.6,
                    "batch_size": batch_size,
                    "seed": 0,
                    "solved": True,
                    "search_time_s": 0.1,
                    "nodes_generated": 100,
                    "path_cost": 4.0,
                    "path_action_count": 4,
                    "xtr_cand_total": xtr_val,
                    "disallowed_blob": {"should": "be-dropped"},
                }
            ]
        )
        cfg_meta = {
            "config_id": cid,
            "is_representative": True,
            "expansion_margin": float("inf"),
            "cost_weight": 0.6,
            "batch_size": batch_size,
            "workload_scope": classify_workload_scope(batch_size),
            "gpu_workload_eligible": batch_size >= 1024,
        }
        return SearchSweepReport(
            summary_df=summary_df,
            results_df=results_df,
            representative_summary=summary,
            representative_config=cfg_meta,
            configs=[cfg_meta],
            node_metric_label="Nodes Generated",
            has_benchmark_optimal=False,
            has_benchmark_optimal_cost=False,
        )

    acc_report = AccuracyReport(
        metrics={"mae": 0.5, "bias": 0.1, "spearman": 0.9},
        y_true=np.array([1.0, 2.0, 3.0]),
        y_pred=np.array([1.1, 2.5, 3.0]),
        bins=[
            {"distance": 1.0, "count": 1, "mae": 0.1, "std": 0.0, "bias": 0.1, "overest_rate": 1.0}
        ],
        model_role="heuristic",
        estimator_label="h(s)",
        eval_set_meta={"puzzle_key": "n-puzzle-3", "source_tier": "trajectory_upper_bound"},
    )

    reporter = EvalReporter(logger=None)
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    for out_dir, xtr_val in ((run_a, 42), (run_b, 84)):
        reporter.report_evaluation(
            output_dir=out_dir,
            config_payload={"run_label": "astar", "bad_nan": float("nan")},
            accuracy_report=acc_report,
            search_report=_make_sweep_report(1024, xtr_val),
        )
        # Verify strict JSON (no NaN/Infinity tokens) and schema_version == 3.
        raw_text = (out_dir / "config.json").read_text(encoding="utf-8")
        assert "NaN" not in raw_text and "Infinity" not in raw_text
        parsed = json.loads(raw_text)
        assert parsed["schema_version"] == EVAL_UNIT_SCHEMA_VERSION
        # Verify CSV whitelist keeps xtr_* and drops non-whitelisted columns.
        res_df = pd.read_csv(out_dir / "results.csv")
        assert "xtr_cand_total" in res_df.columns
        assert "disallowed_blob" not in res_df.columns
        assert (out_dir / "eval_summary.png").is_file()

    # Compare >=2 Eval Units -> 3-file Comparison Report (config.json, summary.csv, eval_summary.png).
    cmp_dir = tmp_path / "compare_out"
    compare_eval_units([run_a, run_b], output_dir=cmp_dir, console=Console(quiet=True))
    assert (cmp_dir / "config.json").is_file()
    assert (cmp_dir / "summary.csv").is_file()
    assert (cmp_dir / "eval_summary.png").is_file()
    cmp_cfg = json.loads((cmp_dir / "config.json").read_text(encoding="utf-8"))
    assert cmp_cfg["mode"] == "compare"

    # Reject recursive compare on a compare directory.
    with pytest.raises(ValueError, match="mode='compare'"):
        load_eval_unit(cmp_dir, run_id="cmp")

    # Reject legacy schema_version != 3.
    legacy_dir = tmp_path / "legacy_run"
    legacy_dir.mkdir()
    (legacy_dir / "config.json").write_text(json.dumps({"schema_version": 2, "mode": "single"}))
    (legacy_dir / "summary.csv").write_text("config_id\nc0\n")
    (legacy_dir / "results.csv").write_text("seed\n0\n")
    with pytest.raises(ValueError, match="Unsupported Eval Unit schema"):
        load_eval_unit(legacy_dir, run_id="legacy")

    # Reject write_eval_unit with explicit check that write_eval_unit produces all 4 structured files.
    import matplotlib.pyplot as plt

    fig, _ = plt.subplots()
    try:
        direct_dir = tmp_path / "direct_unit"
        write_eval_unit(
            direct_dir,
            config_payload={"mode": "single"},
            summary_df=pd.DataFrame([{"config_id": "c0", "batch_size": 1024}]),
            results_df=pd.DataFrame([{"seed": 0, "xtr_ok": 1, "extra": 9}]),
            figure=fig,
        )
        loaded = load_eval_unit(direct_dir, run_id="direct")
        assert loaded.config["schema_version"] == EVAL_UNIT_SCHEMA_VERSION
        assert "xtr_ok" in loaded.results_df.columns
        assert "extra" not in loaded.results_df.columns
    finally:
        plt.close(fig)


# Author: tinker495.
# CLI boundary validators in cli/options.py must reject mutually exclusive flags, invalid
# sweeps/bounds, unknown model aliases, -q without neural model, --checkpoint + --blueprint,
# and -her on fixed-target puzzles before starting search or training.
def test_cli_options_boundary_validators() -> None:
    sp = SlidePuzzle(size=3)
    sp_bundle = puzzle_bundles["n-puzzle"]

    # resolve_model_ref: local path vs registered alias vs unknown alias.
    local_ref = resolve_model_ref("./my_model.pkl", sp_bundle, "heuristic", sp)
    assert local_ref.path == Path("./my_model.pkl")
    reg_ref = resolve_model_ref("default", sp_bundle, "heuristic", sp)
    assert reg_ref.alias == "default"
    with pytest.raises(ValueError, match="Unknown heuristic model alias"):
        resolve_model_ref("nonexistent_alias", sp_bundle, "heuristic", sp)

    # resolve_benchmark: mutually exclusive --benchmark and --puzzle; --puzzle-args guard.
    with pytest.raises(ValueError, match="not both"):
        resolve_benchmark(
            dataclasses.asdict(
                BenchmarkArgs(benchmark_key="slide15-deepcubea", puzzle_key="n-puzzle")
            )
        )
    with pytest.raises(ValueError, match="--puzzle-args requires --puzzle"):
        resolve_benchmark(dataclasses.asdict(BenchmarkArgs(puzzle_args='{"size": 3}')))
    with pytest.raises(ValueError, match="require --benchmark"):
        resolve_benchmark(dataclasses.asdict(BenchmarkArgs(puzzle_key="n-puzzle", sample_limit=2)))

    # resolve_search: rejects batch_size > max_node_size and unknown preset.
    base_search = dataclasses.asdict(SearchArgs(batch_size=200, max_node_size=100))
    base_search["puzzle_bundle"] = sp_bundle
    base_search["puzzle_name"] = "n-puzzle"
    with pytest.raises(ValueError, match="cannot exceed max_node_size"):
        resolve_search(base_search)

    bad_preset = dataclasses.asdict(SearchArgs(search_preset="no_such_preset"))
    bad_preset["puzzle_bundle"] = sp_bundle
    bad_preset["puzzle_name"] = "n-puzzle"
    with pytest.raises(ValueError, match="Search preset"):
        resolve_search(bad_preset)

    # resolve_eval: parses comma-separated sweeps and rejects invalid negative/inf cost_weight.
    good_eval = dataclasses.asdict(
        EvalArgs(
            batch_size="128,256",
            cost_weight="0.5,1.0",
            expansion_margin="inf,0.0",
            max_node_size=1024,
        )
    )
    good_eval["puzzle_bundle"] = sp_bundle
    good_eval["puzzle_name"] = "n-puzzle"
    resolved_eval = resolve_eval(good_eval)["eval_options"]
    assert resolved_eval.batch_size == [128, 256]
    assert resolved_eval.cost_weight == [0.5, 1.0]
    assert resolved_eval.expansion_margin == [float("inf"), 0.0]

    bad_eval = dataclasses.asdict(EvalArgs(cost_weight="-0.5"))
    bad_eval["puzzle_bundle"] = sp_bundle
    bad_eval["puzzle_name"] = "n-puzzle"
    with pytest.raises(ValueError, match="Invalid cost_weight"):
        resolve_eval(bad_eval)

    # resolve_search_model: -q (--use-quantize) without --neural or --model must fail.
    sm_kwargs = dataclasses.asdict(SearchModelArgs(use_quantize=True, neural=False, model=None))
    sm_kwargs.update(puzzle=sp, puzzle_name="n-puzzle", puzzle_bundle=sp_bundle)
    with pytest.raises(ValueError, match="--use-quantize"):
        resolve_search_model(sm_kwargs, "heuristic", is_benchmark=False)

    # resolve_train_model: --checkpoint + --blueprint conflict and -her on fixed-target puzzle.
    t_conflict = dataclasses.asdict(
        HeuristicTrainArgs(
            puzzle="n-puzzle-3",
            preset="davi",
            checkpoint="some.pkl",
            blueprint="slidepuzzle/resmlp",
        )
    )
    t_conflict = resolve_puzzle(t_conflict, default_hard=True, use_seeds_flag=False)
    t_conflict = resolve_train(t_conflict, preset_category="heuristic_train")
    with pytest.raises(ValueError, match="--checkpoint cannot be combined"):
        resolve_train_model(t_conflict, "heuristic")

    t_her = dataclasses.asdict(
        HeuristicTrainArgs(puzzle="n-puzzle-3", preset="davi", using_hindsight_target=True)
    )
    t_her = resolve_puzzle(t_her, default_hard=True, use_seeds_flag=False)
    t_her = resolve_train(t_her, preset_category="heuristic_train")
    with pytest.raises(ValueError, match="--using-hindsight-target"):
        resolve_train_model(t_her, "heuristic")


# Author: tinker495.
# cli/search_outcome.py, cli/verification.py, and helpers/path_steps.py must normalize solved
# and unsolved results cleanly, replay actions into PathSteps with cumulative costs, and turn
# benchmark verifier exceptions into structured BenchmarkVerification errors without crashing.
def test_search_outcome_verification_and_path_steps_contracts() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = MicroGraphPuzzle(
            num_nodes=4,
            edges=[(0, 1, 2.0), (1, 2, 3.0), (2, 3, 1.5)],
            start_node=0,
            goal_node=3,
            reversible=False,
        )
        sc = puzzle.make_solve_config(3)
        start = puzzle.make_state(0)
        # Find exact forward action sequence along 0 -> 1 -> 2 -> 3.
        actions = []
        cur = start
        for expected_next in (1, 2, 3):
            nbrs, costs = puzzle.get_neighbours(sc, cur)
            act = int(np.flatnonzero(np.isfinite(np.asarray(costs)))[0])
            actions.append(act)
            cur = jax.tree.map(lambda x: x[act], nbrs)
            assert int(cur.node) == expected_next

        trace = SolutionTrace.from_raw(solved=True, raw_actions=actions, action_pad=255)
        steps = build_path_steps_from_trace(puzzle, sc, start, trace)
        assert len(steps) == 4
        assert [s.cost for s in steps] == pytest.approx([0.0, 2.0, 5.0, 6.5], abs=1e-6)
        assert [int(s.state.node) for s in steps] == [0, 1, 2, 3]
        assert [s.action for s in steps] == [*actions, None]

        # Normalise solved result, attach solution path & benchmark verification.
        fake_res = types.SimpleNamespace(
            solved=jnp.bool_(True),
            generated_size=jnp.int32(12),
            solved_cost=jnp.float32(6.5),
            to_solution_trace=lambda *, puzzle=None: trace,
        )
        outcome = normalise_search_result(fake_res)  # type: ignore[arg-type]
        assert outcome.solved is True and outcome.generated_size == 12

        ok_bench = types.SimpleNamespace(verify_solution=lambda *_a, **_kw: True)
        sample = types.SimpleNamespace(optimal_path_costs=6.5)
        enriched = with_solution_path(
            outcome,
            fake_res,  # type: ignore[arg-type]
            puzzle=puzzle,
            solve_config=sc,
            initial_state=start,
            benchmark=ok_bench,
            benchmark_sample=sample,
        )
        item = build_evaluation_result_item(
            run_identifier=7, outcome=enriched, search_time_s=0.25, benchmark_sample=sample
        )
        assert item["solved"] is True
        assert item["is_optimal"] is True
        assert item["cost_gap"] == pytest.approx(0.0, abs=1e-6)
        assert item["path_action_count"] == 3

        # Verifier raising an exception must be captured as benchmark_verification_error.
        def _boom(*_a: Any, **_kw: Any) -> bool:
            raise RuntimeError("verifier exploded")

        bad_bench = types.SimpleNamespace(verify_solution=_boom)
        ver = verify_benchmark_path(
            benchmark=bad_bench,
            puzzle=puzzle,
            benchmark_sample=sample,
            states=enriched.path_states,
            actual_actions=enriched.path_actions,
        )
        assert ver.matches_optimal_path is None
        assert ver.benchmark_verification_error == "verifier exploded"
        assert build_benchmark_action_strings(puzzle=puzzle, actual_actions=actions) == [
            f"a{a}" for a in actions
        ]
