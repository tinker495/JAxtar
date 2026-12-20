"""Training-eval bf16 alignment and preferred_eval_batch_size specifications approved by tinker495."""

from __future__ import annotations

import contextlib
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from puxle import RubiksCube, SlidePuzzle

from cli.train_commands import train_session
from cli.train_commands.train_session import (
    TrainingEvalContext,
    finalize_training,
    run_training_eval,
)
from config.pydantic_models import DistTrainOptions, EvalOptions, PuzzleOptions
from helpers.metrics import AccuracyReport, SearchConfigSummary, SearchSweepReport
from heuristic.neuralheuristic.neuralheuristic_base import NeuralHeuristic
from neural_util.blueprint import ResMLPSpec, resolve_blueprint_for_puzzle
from neural_util.dtypes import DTYPE
from neural_util.neural_distance_base import (
    _GPU_L2_TARGET_BYTES,
    _PREFERRED_EVAL_CAPS,
)
from neural_util.param_manager import align_params_dtype, load_params_with_metadata


def _analytical_resmlp_cap(backbone: ResMLPSpec, effective_param_bytes: int) -> int:
    bytes_per_sample = max(
        2.6 * backbone.initial_dim,
        10.0 * backbone.hidden_dim * backbone.hidden_node_multiplier,
    )
    available_bytes = max(
        16 * 1024 * 1024,
        _GPU_L2_TARGET_BYTES - int(0.25 * effective_param_bytes),
    )
    raw_cap = available_bytes / bytes_per_sample
    eligible = [cap for cap in _PREFERRED_EVAL_CAPS if cap <= raw_cap]
    return eligible[-1] if eligible else _PREFERRED_EVAL_CAPS[0]


def _collection_dtypes(params: Any) -> dict[str, set[str]]:
    if not isinstance(params, dict):
        return {}
    return {
        col: {str(leaf.dtype) for leaf in jax.tree_util.tree_leaves(tree)}
        for col, tree in params.items()
    }


def _dummy_accuracy_report() -> AccuracyReport:
    return AccuracyReport(
        metrics={"mae": 0.5},
        y_true=np.array([1.0], dtype=np.float64),
        y_pred=np.array([1.5], dtype=np.float64),
        bins=[],
        model_role="heuristic",
        estimator_label="h(s)",
        eval_set_meta={},
    )


def _dummy_sweep_report() -> SearchSweepReport:
    summary = SearchConfigSummary(
        config_id="em_inf_cw_0.6_bs_1024",
        is_representative=True,
        expansion_margin=float("inf"),
        cost_weight=0.6,
        batch_size=1024,
        workload_scope="gpu_workload",
        gpu_workload_eligible=True,
        n_requested=1,
        n_attempted=1,
        n_solved=1,
        early_stopped=False,
        success_rate=100.0,
        nodes_median=10.0,
        nodes_mean=10.0,
        time_s_median=0.01,
        time_s_mean=0.01,
        path_cost=1.0,
    )
    return SearchSweepReport(
        summary_df=pd.DataFrame(
            [summary.to_row_dict(include_optimal=False, include_cost_gap=False)]
        ),
        results_df=pd.DataFrame(),
        representative_summary=summary,
        representative_config={"config_id": summary.config_id},
        configs=[{"config_id": summary.config_id}],
        node_metric_label="Nodes Generated",
        has_benchmark_optimal=False,
        has_benchmark_optimal_cost=False,
    )


# Author: tinker495.
# Body matmuls execute in DTYPE (bfloat16) even when training or direct callers hold
# float32 master weights. preferred_eval_batch_size must therefore cap floating-point
# parameter leaf bytes at DTYPE width so float32 models do not suffer the artificial L2
# budget cliff (e.g. rubikscube/resmlp falling from 4096 to 2048 under fp32), while
# preserving exact narrower/non-floating leaf widths such as 1-byte AQT int8 qvalues,
# 1-byte float8 weights, and 4-byte int32 metadata leaves.
def test_preferred_eval_batch_size_caps_floating_leaves_to_compute_dtype() -> None:
    compute_itemsize = int(jnp.dtype(DTYPE).itemsize)

    with jax.default_device(jax.devices("cpu")[0]):
        rc = RubiksCube()
        for bp_name, expected_bucket in (
            ("rubikscube/resmlp", 4096),
            ("rubikscube/resmlp-4m", 8192),
        ):
            bp = resolve_blueprint_for_puzzle(bp_name, (), rc)
            assert isinstance(bp.backbone, ResMLPSpec)
            model = NeuralHeuristic(rc, bp)
            shape_tree = jax.eval_shape(model.get_new_params)
            total_params = sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(shape_tree))

            # Derive the expected cap analytically from _GPU_L2_TARGET_BYTES and DTYPE width.
            analytical_cap = _analytical_resmlp_cap(bp.backbone, total_params * compute_itemsize)
            assert analytical_cap == expected_bucket
            if bp_name == "rubikscube/resmlp":
                # Confirm the analytical cliff: uncapped fp32 (4 B/param) would fall to 2048.
                assert _analytical_resmlp_cap(bp.backbone, total_params * 4) == 2048

            model.params = jax.tree_util.tree_map(
                lambda s: np.zeros(s.shape, dtype=np.float32), shape_tree
            )
            cap_fp32 = model.preferred_eval_batch_size
            model.params = align_params_dtype(model.params, jnp.bfloat16)
            cap_bf16 = model.preferred_eval_batch_size
            model.params = None

            assert cap_fp32 == analytical_cap
            assert cap_bf16 == analytical_cap
            assert cap_fp32 == cap_bf16

        # Synthetic 40M-element boundary cases on rubikscube/resmlp (bytes_per_sample=13,000):
        #   1 B/elem -> 40 MB -> (65.01M - 10M)/13000 = 4231.7 -> 4096
        #   2 B/elem -> 80 MB -> (65.01M - 20M)/13000 = 3462.4 -> 2048
        #   4 B/elem -> 160 MB -> (65.01M - 40M)/13000 = 1924.0 -> 1024
        resmlp_bp = resolve_blueprint_for_puzzle("rubikscube/resmlp", (), rc)
        assert isinstance(resmlp_bp.backbone, ResMLPSpec)
        boundary_model = NeuralHeuristic(rc, resmlp_bp)
        n_elems = 40_000_000

        cases: list[tuple[str, Any, int, int]] = [
            ("jax_int8", {"aqt": {"q": jnp.zeros((n_elems,), dtype=jnp.int8)}}, 1, 4096),
            ("np_int8", {"aqt": {"q": np.zeros((n_elems,), dtype=np.int8)}}, 1, 4096),
            (
                "jax_float8",
                {"params": {"w": jnp.zeros((n_elems,), dtype=jnp.float8_e4m3fn)}},
                min(1, compute_itemsize),
                4096,
            ),
            (
                "jax_float32",
                {"params": {"w": jnp.zeros((n_elems,), dtype=jnp.float32)}},
                min(4, compute_itemsize),
                2048,
            ),
            (
                "np_float32",
                {"params": {"w": np.zeros((n_elems,), dtype=np.float32)}},
                min(4, compute_itemsize),
                2048,
            ),
            ("jax_int32", {"meta": {"i": jnp.zeros((n_elems,), dtype=jnp.int32)}}, 4, 1024),
        ]
        for label, param_tree, effective_itemsize, expected_bucket in cases:
            analytical_cap = _analytical_resmlp_cap(
                resmlp_bp.backbone, n_elems * effective_itemsize
            )
            assert analytical_cap == expected_bucket, label
            boundary_model.params = param_tree
            assert boundary_model.preferred_eval_batch_size == analytical_cap, label
            boundary_model.params = None


# Author: tinker495.
# Training evaluation must align search-sweep weights to INFERENCE_PARAM_DTYPE (bf16) so
# in-training Eval/search matches checkpoint serving (to_inference), while enforcing all
# three training invariants: (1) finalize_training checkpoints stay float32, (2) Stage 1
# accuracy evaluation runs before the bf16 swap on float32 orig_params to avoid double-JIT
# of ModelAccuracyEvaluator._predict, and (3) orig_params is unconditionally restored on
# normal return and on exceptions (including align_params_dtype failure), with no-op guards
# when INFERENCE_PARAM_DTYPE is None or orig_params is None.
def test_run_training_eval_aligns_search_params_and_restores_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = SlidePuzzle(size=3)
        bp = resolve_blueprint_for_puzzle(
            "slidepuzzle/resmlp",
            ("backbone.initial_dim=16", "backbone.hidden_dim=16", "backbone.Res_N=1"),
            puzzle,
        )
        model = NeuralHeuristic.from_blueprint(puzzle, bp)
        assert "params" in model.params and "batch_stats" in model.params
        orig_params: dict[str, Any] = {
            **model.params,
            "meta": {"step_counter": jnp.array(7, dtype=jnp.int32)},
        }
        model.params = orig_params

        events: list[tuple[str, bool, dict[str, set[str]]]] = []
        expected_orig_ref: list[Any] = [orig_params]

        class _FakePbar:
            @contextlib.contextmanager
            def pause(self):
                yield

        class _FakeAccuracyEvaluator:
            def evaluate(self, params: Any) -> AccuracyReport:
                events.append(
                    ("accuracy", params is expected_orig_ref[0], _collection_dtypes(params))
                )
                return _dummy_accuracy_report()

        class _FakeReporter:
            def report_evaluation(self, **kwargs: Any) -> None:
                del kwargs
                events.append(
                    (
                        "report",
                        model.params is expected_orig_ref[0],
                        _collection_dtypes(model.params),
                    )
                )

        class _FakeSweepEvaluator:
            def __init__(self, **kwargs: Any) -> None:
                sm = kwargs["search_model"]
                self.search_model = sm
                self.benchmark_meta = None
                events.append(
                    ("sweep_init", sm.params is expected_orig_ref[0], _collection_dtypes(sm.params))
                )

            def run(self) -> SearchSweepReport:
                sm = self.search_model
                events.append(
                    ("sweep_run", sm.params is expected_orig_ref[0], _collection_dtypes(sm.params))
                )
                if sm.params is not None:
                    out = sm._model_values(
                        sm.params, puzzle.SolveConfig.default(), puzzle.State.default()
                    )
                    assert bool(jnp.all(jnp.isfinite(out)))
                return _dummy_sweep_report()

        ctx = TrainingEvalContext(
            train_options=DistTrainOptions(eval_count=1, accuracy_eval_count=1),
            search_model=model,
            search_model_name="heuristic",
            eval_puzzle=puzzle,
            eval_puzzle_name="n-puzzle-3",
            eval_puzzle_opts=PuzzleOptions(puzzle="n-puzzle-3"),
            eval_kwargs={},
            reporter=_FakeReporter(),  # type: ignore[arg-type]
            accuracy_evaluator=_FakeAccuracyEvaluator(),  # type: ignore[arg-type]
            pbar=_FakePbar(),
        )

        monkeypatch.setattr(train_session, "print_config", lambda *args, **kwargs: None)
        monkeypatch.setattr(train_session, "SearchSweepEvaluator", _FakeSweepEvaluator)

        # 1. Normal path: fp32 Stage 1 accuracy -> bf16 Stage 2 sweep -> fp32 restore -> report.
        run_training_eval(
            ctx=ctx,
            step=10,
            eval_options=EvalOptions(num_eval=1),
            output_dir=tmp_path / "eval_normal",
        )
        expected_fp32_dtypes = {
            "params": {"float32"},
            "batch_stats": {"float32"},
            "meta": {"int32"},
        }
        expected_bf16_dtypes = {
            "params": {"bfloat16"},
            "batch_stats": {"bfloat16"},
            "meta": {"int32"},
        }
        assert [name for name, _, _ in events] == ["accuracy", "sweep_init", "sweep_run", "report"]
        assert events[0] == ("accuracy", True, expected_fp32_dtypes)
        assert events[1] == ("sweep_init", False, expected_bf16_dtypes)
        assert events[2] == ("sweep_run", False, expected_bf16_dtypes)
        assert events[3] == ("report", True, expected_fp32_dtypes)
        assert model.params is orig_params
        assert _collection_dtypes(orig_params) == expected_fp32_dtypes

        # 2. Exception in evaluator.run() still restores orig_params (fp32).
        class _ExplodingSweepEvaluator(_FakeSweepEvaluator):
            def run(self) -> SearchSweepReport:
                raise RuntimeError("sweep failed")

        with monkeypatch.context() as mp:
            mp.setattr(train_session, "SearchSweepEvaluator", _ExplodingSweepEvaluator)
            with pytest.raises(RuntimeError, match="sweep failed"):
                run_training_eval(
                    ctx=ctx,
                    step=10,
                    eval_options=EvalOptions(num_eval=1),
                    output_dir=tmp_path / "eval_run_error",
                )
        assert model.params is orig_params
        assert _collection_dtypes(model.params) == expected_fp32_dtypes

        # 3. Exception in align_params_dtype() restores orig_params without UnboundLocalError.
        with monkeypatch.context() as mp:
            mp.setattr(
                train_session,
                "align_params_dtype",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(MemoryError("simulated oom")),
            )
            with pytest.raises(MemoryError, match="simulated oom"):
                run_training_eval(
                    ctx=ctx,
                    step=10,
                    eval_options=EvalOptions(num_eval=1),
                    output_dir=tmp_path / "eval_align_error",
                )
        assert model.params is orig_params
        assert _collection_dtypes(model.params) == expected_fp32_dtypes

        # 4. Guard: INFERENCE_PARAM_DTYPE=None leaves params unswapped in fp32.
        events.clear()
        with monkeypatch.context() as mp:
            mp.setattr(train_session, "INFERENCE_PARAM_DTYPE", None)
            run_training_eval(
                ctx=ctx,
                step=10,
                eval_options=EvalOptions(num_eval=1),
                output_dir=tmp_path / "eval_dtype_none",
            )
        assert events[1] == ("sweep_init", True, expected_fp32_dtypes)
        assert events[2] == ("sweep_run", True, expected_fp32_dtypes)
        assert model.params is orig_params

        # 5. Guard: orig_params=None is a safe no-op.
        events.clear()
        model.params = None
        expected_orig_ref[0] = None
        run_training_eval(
            ctx=ctx,
            step=10,
            eval_options=EvalOptions(num_eval=1),
            output_dir=tmp_path / "eval_params_none",
            precomputed_accuracy=_dummy_accuracy_report(),
        )
        assert events == [
            ("sweep_init", True, {}),
            ("sweep_run", True, {}),
            ("report", True, {}),
        ]
        assert model.params is None

        # 6. finalize_training saves float32 checkpoint before bf16 search eval and restores fp32.
        events.clear()
        fp32_final_params = NeuralHeuristic.from_blueprint(puzzle, bp).params
        model.params = fp32_final_params
        expected_orig_ref[0] = fp32_final_params
        fake_state = types.SimpleNamespace(get_full_eval_params=lambda: fp32_final_params)
        fake_logger = types.SimpleNamespace(
            log_dir=str(tmp_path),
            log_artifact=lambda *_args, **_kwargs: None,
            close=lambda: None,
        )
        finalize_training(
            ctx=ctx,
            state=fake_state,  # type: ignore[arg-type]
            save_prefix="heuristic",
            steps=10,
            eval_options=EvalOptions(num_eval=1),
            logger=fake_logger,
        )

        saved_params, _ = load_params_with_metadata(str(tmp_path / "heuristic_final.pkl"))
        assert _collection_dtypes(saved_params) == {
            "params": {"float32"},
            "batch_stats": {"float32"},
        }
        assert events[0] == (
            "accuracy",
            True,
            {"params": {"float32"}, "batch_stats": {"float32"}},
        )
        assert events[1] == (
            "sweep_init",
            False,
            {"params": {"bfloat16"}, "batch_stats": {"bfloat16"}},
        )
        assert events[2] == (
            "sweep_run",
            False,
            {"params": {"bfloat16"}, "batch_stats": {"bfloat16"}},
        )
        assert model.params is fp32_final_params
        assert _collection_dtypes(model.params) == {
            "params": {"float32"},
            "batch_stats": {"float32"},
        }
