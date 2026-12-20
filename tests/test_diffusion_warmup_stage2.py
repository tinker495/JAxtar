"""Stage-2 TD continuation, LR/logger step sync, lineage, and compatibility specs approved by tinker495."""

from __future__ import annotations

import dataclasses
import importlib
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest
from pydantic import ValidationError
from puxle import SlidePuzzle

from cli.options import (
    HeuristicTrainArgs,
    QFunctionTrainArgs,
    resolve_puzzle,
    resolve_stage_continuation,
    resolve_train,
    resolve_train_model,
)
from cli.train_commands.dist_train_command import (
    _should_update_hard_target,
    run_heuristic_training,
    run_qfunction_training,
)
from cli.train_commands.train_session import (
    TrainingEvalContext,
    finalize_training,
    init_train_key,
    setup_train_state,
)
from config import train_presets
from config.pydantic_models import DistTrainOptions, EvalOptions, PuzzleOptions
from helpers.eval_reporter import EvalReporter
from helpers.logger import create_logger
from helpers.metrics import AccuracyReport
from helpers.util import compute_file_sha256
from heuristic.neuralheuristic.neuralheuristic_base import NeuralHeuristic
from neural_util.blueprint import resolve_blueprint_for_puzzle
from neural_util.param_manager import CheckpointTrainingMetadata
from train_util.optimizer import _build_lr_schedule, get_learning_rate, setup_optimizer

matplotlib.use("Agg")


def _tiny_blueprint(puzzle: SlidePuzzle, *, hlg: bool = False):
    overrides = [
        "backbone.initial_dim=16",
        "backbone.hidden_dim=16",
        "backbone.Res_N=1",
    ]
    if hlg:
        overrides.extend(
            [
                "head.kind=hlg",
                "head.categorial_n=16",
                "head.vmin=-1.0",
                "head.vmax=15.0",
                "head.sigma=1.0",
            ]
        )
    return resolve_blueprint_for_puzzle("slidepuzzle/resmlp", tuple(overrides), puzzle)


# Author: tinker495.
# setup_optimizer with lr_step_offset=0 must reproduce the baseline schedule bit-for-bit,
# while a positive lr_step_offset must skip linear warmup and continue exponential decay
# at the exact integrated schedule point (matching Stage-1 500 + Stage-2 750 against
# integrated 1250 steps at step 500 ~3.58e-4 and at the final step).
def test_lr_step_offset_matches_integrated_schedule_and_skips_warmup() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        params = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
        grads = {"w": jnp.ones((4, 4), dtype=jnp.float32)}

        # Default offset=0 is bit-identical to explicit un-offset schedule.
        tx_default, st_default = setup_optimizer(
            params,
            steps=10,
            one_iter_size=8,
            optimizer_name="adam",
            lr_init=1e-3,
            lr_schedule="exponential",
        )
        tx_zero, st_zero = setup_optimizer(
            params,
            steps=10,
            one_iter_size=8,
            optimizer_name="adam",
            lr_init=1e-3,
            lr_schedule="exponential",
            lr_step_offset=0,
        )
        for _ in range(12):
            assert float(get_learning_rate(st_default)) == float(get_learning_rate(st_zero))
            _, st_default = tx_default.update(grads, st_default, params)
            _, st_zero = tx_zero.update(grads, st_zero, params)

        # Production-scale 500 + 750 schedule parity with integrated 1250 steps (batch=16.78M, mb=8192).
        one_iter_size = 2048
        stage1_grad_updates = 500 * one_iter_size  # 1,024,000
        stage2_grad_updates = 750 * one_iter_size  # 1,536,000

        integrated_sched = _build_lr_schedule(
            peak_lr=1e-3,
            warmup_steps=one_iter_size,
            schedule_name="exponential",
            min_lr_ratio=None,
            lr_step_offset=0,
        )
        stage2_sched = _build_lr_schedule(
            peak_lr=1e-3,
            warmup_steps=one_iter_size,
            schedule_name="exponential",
            min_lr_ratio=None,
            lr_step_offset=stage1_grad_updates,
        )

        # Stage-2 initial LR skips linear warmup and matches integrated step 1,024,000 exactly.
        lr_s2_start = float(stage2_sched(0))
        lr_int_s500_start = float(integrated_sched(stage1_grad_updates))
        assert lr_s2_start == pytest.approx(lr_int_s500_start, rel=0.0, abs=0.0)

        # Stage-2 first outer-step end LR matches integrated Step 500 LR (~3.58e-4).
        lr_s2_step0_end = float(stage2_sched(one_iter_size - 1))
        lr_int_step500_end = float(integrated_sched(stage1_grad_updates + one_iter_size - 1))
        assert lr_s2_step0_end == pytest.approx(lr_int_step500_end, rel=0.0, abs=0.0)
        assert lr_s2_step0_end == pytest.approx(3.5823e-4, rel=1e-3)

        # Stage-2 final outer-step end LR matches integrated final Step 1249 LR exactly.
        lr_s2_final = float(stage2_sched(stage2_grad_updates - 1))
        lr_int_final = float(integrated_sched(stage1_grad_updates + stage2_grad_updates - 1))
        assert lr_s2_final == pytest.approx(lr_int_final, rel=0.0, abs=0.0)

        # setup_optimizer wires the shifted schedule into opt_state at init.
        _, st_stage2 = setup_optimizer(
            params,
            steps=750,
            one_iter_size=one_iter_size,
            optimizer_name="adam",
            lr_init=1e-3,
            lr_schedule="exponential",
            lr_step_offset=stage1_grad_updates,
        )
        assert float(get_learning_rate(st_stage2)) == pytest.approx(lr_int_s500_start, rel=1e-7)

        # Constant schedule and min_lr_ratio floor respect positive lr_step_offset without warmup.
        _, st_const = setup_optimizer(
            params,
            steps=10,
            one_iter_size=100,
            optimizer_name="adam",
            lr_init=2e-3,
            lr_schedule="constant",
            lr_step_offset=10,
        )
        assert float(get_learning_rate(st_const)) == pytest.approx(2e-3, rel=1e-7)

        _, st_floor = setup_optimizer(
            params,
            steps=10,
            one_iter_size=100,
            optimizer_name="adam",
            lr_init=1e-3,
            lr_schedule="exponential",
            min_lr_ratio=0.1,
            lr_step_offset=50_000_000,
        )
        assert float(get_learning_rate(st_floor)) == pytest.approx(1e-4, rel=1e-7)

        # Small positive offset below warmup_steps still skips linear warmup.
        _, st_small_pos = setup_optimizer(
            params,
            steps=10,
            one_iter_size=100,
            optimizer_name="adam",
            lr_init=1e-3,
            lr_schedule="exponential",
            lr_step_offset=10,
        )
        assert float(get_learning_rate(st_small_pos)) == pytest.approx(1e-3, rel=1e-7)

        with pytest.raises(ValueError, match="lr_step_offset"):
            setup_optimizer(
                params, steps=1, one_iter_size=1, optimizer_name="adam", lr_step_offset=-1
            )
        with pytest.raises(ValueError, match="lr_step_offset"):
            setup_optimizer(
                params, steps=1, one_iter_size=1, optimizer_name="adam", lr_step_offset=True
            )


# Author: tinker495.
# All 4 logger backends (WandbLogger, TensorboardLogger, AimLogger, NoOpLogger), EvalReporter,
# and finalize_training must record non-zero Stage-2 global steps (log_step_offset + i up to
# log_step_offset + steps) monotonically without rebasing, and Stage-2 eval/hard-target ticks
# must align 1:1 with the TD segment of integrated diffusion_distance_warmup_* runs.
def test_all_four_logger_backends_and_eval_ticks_align_with_integrated_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    orig_import = importlib.import_module

    wandb_logs: list[tuple[int, dict[str, Any]]] = []
    tb_events: list[tuple[str, str, int]] = []
    aim_events: list[tuple[str, int]] = []

    class _DummyWandbRun:
        url = "https://wandb.local/stage2"

        def log_artifact(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class _DummyAimRepo:
        path = str(tmp_path / ".aim")

    class _DummyAimRun:
        def __init__(self, experiment: str) -> None:
            self.experiment = experiment
            self.name: str | None = None
            self.repo = _DummyAimRepo()
            self.hash = "cafe1234"
            self.meta: dict[str, Any] = {}

        def __setitem__(self, key: str, value: Any) -> None:
            self.meta[key] = value

        def track(self, _value: Any, *, name: str, step: int) -> None:
            aim_events.append((name, step))

        def set(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def close(self) -> None:
            pass

    class _DummySummaryWriter:
        def __init__(self, _log_dir: str) -> None:
            pass

        def add_text(self, tag: str, _text: str, step: int = 0) -> None:
            if tag not in ("Configuration", "Git Commit") and not tag.startswith("Artifacts/"):
                tb_events.append(("text", tag, step))

        def add_scalar(self, tag: str, _value: float, step: int) -> None:
            tb_events.append(("scalar", tag, step))

        def add_histogram(self, tag: str, _values: Any, step: int) -> None:
            tb_events.append(("hist", tag, step))

        def add_image(self, tag: str, _image: Any, step: int, **_kw: Any) -> None:
            tb_events.append(("image", tag, step))

        def add_figure(self, tag: str, _figure: Any, step: int, **_kw: Any) -> None:
            tb_events.append(("figure", tag, step))

        def close(self) -> None:
            pass

    stub_wandb = types.SimpleNamespace(
        init=lambda **_kw: _DummyWandbRun(),
        config=types.SimpleNamespace(update=lambda *_a, **_kw: None),
        log=lambda payload, *, step: wandb_logs.append((step, dict(payload))),
        Histogram=lambda values: ("hist", len(values)),
        Image=lambda image: ("img", image),
        Table=lambda columns, data: ("table", columns, data),
        Artifact=lambda **_kw: types.SimpleNamespace(
            add_file=lambda _p: None, add_dir=lambda _p: None
        ),
        finish=lambda: None,
    )
    stub_aim = types.SimpleNamespace(
        Run=lambda experiment: _DummyAimRun(experiment),
        Distribution=lambda values: ("dist", values),
        Image=lambda img: ("img", img),
        Text=lambda text: ("text", text),
    )
    stub_tb = types.SimpleNamespace(SummaryWriter=_DummySummaryWriter)

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "wandb":
            return stub_wandb
        if name == "aim":
            return stub_aim
        if name == "tensorboardX":
            return stub_tb
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    import matplotlib.pyplot as plt

    fig, _ax = plt.subplots()
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    hist_vals = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    acc_report = AccuracyReport(
        metrics={"mae": 0.42},
        y_true=np.array([1.0, 2.0], dtype=np.float32),
        y_pred=np.array([1.2, 2.5], dtype=np.float32),
        bins=[],
        model_role="heuristic",
        estimator_label="h(s)",
        eval_set_meta={"source_tier": "test"},
    )
    puzzle, model = SlidePuzzle(size=3), None
    model = NeuralHeuristic.from_blueprint(puzzle, _tiny_blueprint(puzzle))
    _, _, dummy_state = setup_train_state(
        model,
        DistTrainOptions(steps=2, dataset_batch_size=32, train_minibatch_size=16),
        steps=2,
        one_iter_size=2,
    )

    try:
        for backend in ("wandb", "tensorboard", "aim", "none"):
            logger = create_logger(backend, f"stage2-{backend}", {}, run_name="arm")
            reporter = EvalReporter(logger)
            logger.log_histogram("Metrics/target/dist", hist_vals, 500)
            logger.log_scalars({"Diagnostics/lr": 3.58e-4}, 500)
            reporter.log_accuracy_only(acc_report, step=500)
            logger.log_scalar("Metrics/loss", 1.2, 501)
            logger.log_table("Eval/tables/summary", ["col"], [[1]], 750)
            logger.log_image("Eval/images/sample", img, 750)
            logger.log_figure("Eval/plots/summary", fig, 750)

            dummy_ctx = TrainingEvalContext(
                train_options=DistTrainOptions(eval_count=0, accuracy_eval_count=1),
                search_model=model,
                search_model_name="heuristic",
                eval_puzzle=puzzle,
                eval_puzzle_name="n-puzzle-3",
                eval_puzzle_opts=PuzzleOptions(puzzle="n-puzzle-3"),
                eval_kwargs={},
                reporter=reporter,
                accuracy_evaluator=types.SimpleNamespace(evaluate=lambda _p: acc_report),  # type: ignore[arg-type]
                pbar=None,
            )
            finalize_training(
                ctx=dummy_ctx,
                state=dummy_state,
                save_prefix="heuristic",
                steps=750,
                eval_options=EvalOptions(num_eval=0),
                logger=logger,
                final_step=1250,
            )
    finally:
        plt.close(fig)

    # WandbLogger coalesces same-step writes (500, 750) and preserves exact non-zero monotonic steps.
    assert [step for step, _payload in wandb_logs] == [500, 501, 750, 1250]
    assert "Metrics/target/dist" in wandb_logs[0][1]
    assert "Diagnostics/lr" in wandb_logs[0][1]
    assert "Eval/accuracy/mae" in wandb_logs[0][1]
    assert "Eval/tables/summary" in wandb_logs[2][1]
    assert "Eval/plots/summary" in wandb_logs[2][1]
    assert "Eval/accuracy/mae" in wandb_logs[3][1]

    # WandbLogger rejects out-of-order steps (including via log_histogram) instead of silently dropping.
    wb_guard = create_logger("wandb", "stage2-guard", {}, run_name="mono")
    wb_guard.log_scalar("a", 1.0, 500)
    wb_guard.log_scalar("a", 2.0, 501)
    with pytest.raises(ValueError, match="non-monotonic"):
        wb_guard.log_scalar("a", 3.0, 500)
    with pytest.raises(ValueError, match="non-monotonic"):
        wb_guard.log_histogram("h", np.array([1.0, 2.0], dtype=np.float32), 500)
    wb_guard.close()

    # TensorBoard and Aim record exact global steps [500, 501, 750, 1250] monotonically.
    tb_steps = [step for _kind, _tag, step in tb_events]
    assert tb_steps == sorted(tb_steps)
    assert set(tb_steps) == {500, 501, 750, 1250}

    aim_steps = [step for _name, step in aim_events]
    assert aim_steps == sorted(aim_steps)
    assert set(aim_steps) == {500, 501, 750, 1250}

    # Verify Stage-2 preset eval ticks and hard-target update cadence align 1:1 with integrated 1250.
    int_preset = train_presets["heuristic_train"]["diffusion_distance_warmup_davi"]
    s2_preset = train_presets["heuristic_train"]["td_from_warmup_davi"]
    offset = int(int_preset.steps * int_preset.warmup_ratio)
    assert offset == 500
    assert s2_preset.steps == 750

    int_eval_iv = max(1, int_preset.steps // int_preset.eval_count)
    s2_eval_iv = max(1, s2_preset.steps // s2_preset.eval_count)
    int_search_ticks = [i for i in range(offset + 1, int_preset.steps) if i % int_eval_iv == 0] + [
        int_preset.steps
    ]
    s2_search_ticks = [offset + i for i in range(1, s2_preset.steps) if i % s2_eval_iv == 0] + [
        offset + s2_preset.steps
    ]
    assert s2_search_ticks == [750, 1000, 1250] == int_search_ticks

    int_acc_iv = max(1, int_preset.steps // int_preset.accuracy_eval_count)
    s2_acc_iv = max(1, s2_preset.steps // s2_preset.accuracy_eval_count)
    int_acc_ticks = [i for i in range(offset, int_preset.steps) if i % int_acc_iv == 0] + [
        int_preset.steps
    ]
    s2_acc_ticks = [offset + i for i in range(0, s2_preset.steps) if i % s2_acc_iv == 0] + [
        offset + s2_preset.steps
    ]
    assert s2_acc_ticks == list(range(500, 1251, 50)) == int_acc_ticks

    # Hard target update steps over TD iterations [500..1249] match integrated warmup_td identically.
    int_last = offset - 1
    s2_last = offset - 1
    int_updates: list[int] = []
    s2_updates: list[int] = []
    for i in range(s2_preset.steps):
        g = offset + i
        if _should_update_hard_target(
            iteration=g,
            last_update_iteration=int_last,
            update_interval=int_preset.update_interval,
            force_update_interval=int_preset.force_update_interval,
            loss=0.0,
            loss_threshold=int_preset.loss_threshold,
        ):
            int_updates.append(g)
            int_last = g
        if _should_update_hard_target(
            iteration=g,
            last_update_iteration=s2_last,
            update_interval=s2_preset.update_interval,
            force_update_interval=s2_preset.force_update_interval,
            loss=0.0,
            loss_threshold=s2_preset.loss_threshold,
        ):
            s2_updates.append(g)
            s2_last = g
    assert s2_updates == int_updates
    assert s2_updates[0] == 512


# Author: tinker495.
# Stage-2 PRNG streams must separate from Stage-1 even under the same fixed --key,
# Stage-2 must reject missing --checkpoint, invalid offsets, and k_max/HER mismatches
# before training begins, warn on batch-size drift, and leave integrated presets unchanged.
def test_stage2_lineage_prng_separation_and_compatibility_guards(tmp_path: Path) -> None:
    # PRNG non-overlap under identical fixed key.
    s1_key, s1_seed = init_train_key(
        DistTrainOptions(key=42, experiment_stage="diffusion_warmup", label="diffusion"),
        log_step_offset=0,
    )
    s2_key_offset, s2_seed = init_train_key(
        DistTrainOptions(key=42, experiment_stage="td_from_warmup", label="td"),
        log_step_offset=500,
    )
    s2_key_zero, _ = init_train_key(
        DistTrainOptions(key=42, experiment_stage="td_from_warmup", label="td"),
        log_step_offset=0,
    )
    assert s1_seed == s2_seed == 42
    assert not np.array_equal(np.asarray(s1_key), np.asarray(s2_key_offset))
    assert not np.array_equal(np.asarray(s1_key), np.asarray(s2_key_zero))
    assert not np.array_equal(np.asarray(s2_key_offset), np.asarray(s2_key_zero))

    # Integrated preset with log_step_offset=0 preserves the exact baseline PRNGKey.
    int_key, _ = init_train_key(DistTrainOptions(key=42), log_step_offset=0)
    np.testing.assert_array_equal(np.asarray(int_key), np.asarray(jax.random.PRNGKey(42)))

    # Existing integrated presets keep default offsets (None -> 0) and experiment_stage='integrated'.
    for key_name in ("diffusion_distance_warmup_davi", "diffusion_distance", "davi"):
        preset = train_presets["heuristic_train"][key_name]
        assert preset.experiment_stage == "integrated"
        assert preset.log_step_offset is None
        assert preset.lr_step_offset is None
    assert (
        train_presets["qfunction_train"]["diffusion_distance_warmup_qlearning"].experiment_stage
        == "integrated"
    )

    # Negative offsets fail at Pydantic validation boundary.
    with pytest.raises(ValidationError):
        DistTrainOptions(log_step_offset=-1)
    with pytest.raises(ValidationError):
        DistTrainOptions(lr_step_offset=-5)
    with pytest.raises(ValidationError, match="td_from_warmup"):
        DistTrainOptions(experiment_stage="td_from_warmup", label="diffusion")

    # Stage-2 preset missing --checkpoint fails at resolve_train_model boundary.
    puzzle = SlidePuzzle(size=3)
    bundle = types.SimpleNamespace(k_max=26, default_blueprint="slidepuzzle/resmlp")
    kwargs = dataclasses.asdict(HeuristicTrainArgs(preset="td_from_warmup_davi"))
    kwargs["puzzle"] = puzzle
    kwargs["puzzle_name"] = "n-puzzle-3"
    kwargs["puzzle_bundle"] = bundle
    kwargs = resolve_train(kwargs, preset_category="heuristic_train")
    with pytest.raises(ValueError, match="--checkpoint"):
        resolve_train_model(kwargs, "heuristic")

    # Save a dummy Stage-1 checkpoint to test compatibility errors, warnings, and overrides.
    model = NeuralHeuristic.from_blueprint(puzzle, _tiny_blueprint(puzzle))
    stage1_meta = CheckpointTrainingMetadata(
        training_stage="diffusion_warmup",
        completed_steps=500,
        completed_grad_updates=1_024_000,
        dataset_batch_size=8192 * 8 * 256,
        train_minibatch_size=8192,
        replay_ratio=1,
        k_max=26,
        using_hindsight_target=False,
        sampling_non_backtracking_steps=1,
    )
    ckpt_path = tmp_path / "stage1.pkl"
    model.save_model(str(ckpt_path), training_metadata=stage1_meta)
    expected_sha = compute_file_sha256(ckpt_path)

    s2_opts = train_presets["heuristic_train"]["td_from_warmup_davi"]
    plan = resolve_stage_continuation(
        train_options=s2_opts,
        k_max=26,
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=None,
        checkpoint_metadata=stage1_meta,
    )
    assert plan.log_step_offset == 500
    assert plan.lr_step_offset == 1_024_000
    assert plan.checkpoint_sha256 == expected_sha
    assert plan.compatibility_warnings == ()

    # Explicit 0 overrides disable auto-inherited offsets.
    plan_zero = resolve_stage_continuation(
        train_options=s2_opts.model_copy(update={"log_step_offset": 0, "lr_step_offset": 0}),
        k_max=26,
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=expected_sha,
        checkpoint_metadata=stage1_meta,
    )
    assert plan_zero.log_step_offset == 0
    assert plan_zero.lr_step_offset == 0

    # k_max and using_hindsight_target mismatches fail fast at boundary.
    with pytest.raises(ValueError, match="k_max"):
        resolve_stage_continuation(
            train_options=s2_opts,
            k_max=30,
            checkpoint_path=str(ckpt_path),
            checkpoint_sha256=expected_sha,
            checkpoint_metadata=stage1_meta,
        )
    with pytest.raises(ValueError, match="using_hindsight_target"):
        resolve_stage_continuation(
            train_options=s2_opts.model_copy(update={"using_hindsight_target": True}),
            k_max=26,
            checkpoint_path=str(ckpt_path),
            checkpoint_sha256=expected_sha,
            checkpoint_metadata=stage1_meta,
        )

    # Batch size and non-backtracking drift record clear warnings without blocking.
    plan_warn = resolve_stage_continuation(
        train_options=s2_opts.model_copy(
            update={"dataset_batch_size": 8192 * 256, "sampling_non_backtracking_steps": 3}
        ),
        k_max=26,
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=expected_sha,
        checkpoint_metadata=stage1_meta,
    )
    assert any("dataset_batch_size" in msg for msg in plan_warn.compatibility_warnings)
    assert any("sampling_non_backtracking_steps" in msg for msg in plan_warn.compatibility_warnings)

    # Non-Stage-2 presets (e.g., fine-tuning with -pre davi) must not trigger Stage-2 k_max errors.
    plan_davi = resolve_stage_continuation(
        train_options=train_presets["heuristic_train"]["davi"],
        k_max=30,
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=expected_sha,
        checkpoint_metadata=stage1_meta,
    )
    assert plan_davi.log_step_offset == 0
    assert plan_davi.lr_step_offset == 0
    assert plan_davi.compatibility_warnings == ()


# Author: tinker495.
# End-to-end Stage-1 -> Stage-2 continuation must work for both NeuralHeuristic and
# NeuralQFunction (including HLGHead), syncing target_params/target_batch_stats to the
# loaded Stage-1 weights before TD step 0, auto-inheriting global logging/LR offsets,
# recording stage1_checkpoint_sha256 lineage in logger config, and advancing steps monotonically.
def test_stage1_to_stage2_end_to_end_heuristic_and_qfunction_hlg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    puzzle = SlidePuzzle(size=3)

    import cli.train_commands.dist_train_command as dtc

    recorded_runs: list[dict[str, Any]] = []
    orig_create_logger = dtc.create_logger

    class _SpyLogger:
        def __init__(self, inner: Any, record: dict[str, Any]) -> None:
            self._inner = inner
            self._record = record
            self.log_dir = inner.log_dir

        def log_scalar(self, tag: str, value: float, step: int) -> None:
            self._record["steps"].append(step)
            self._inner.log_scalar(tag, value, step)

        def log_scalars(self, scalars: dict[str, float], step: int) -> None:
            self._record["steps"].append(step)
            self._inner.log_scalars(scalars, step)

        def log_histogram(self, tag: str, values: Any, step: int) -> None:
            self._record["steps"].append(step)
            self._inner.log_histogram(tag, values, step)

        def log_image(self, tag: str, image: Any, step: int, dataformats: str = "HWC") -> None:
            self._record["steps"].append(step)
            self._inner.log_image(tag, image, step, dataformats=dataformats)

        def log_figure(self, tag: str, figure: Any, step: int) -> None:
            self._record["steps"].append(step)
            self._inner.log_figure(tag, figure, step)

        def log_table(self, tag: str, columns: Any, rows: Any, step: int) -> None:
            self._record["steps"].append(step)
            self._inner.log_table(tag, columns, rows, step)

        def log_artifact(self, *args: Any, **kwargs: Any) -> None:
            self._inner.log_artifact(*args, **kwargs)

        def close(self) -> None:
            self._inner.close()

    def _spy_create_logger(logger_type: str, log_dir_base: str, config: dict[str, Any], **kw: Any):
        inner = orig_create_logger(logger_type, log_dir_base, config, **kw)
        record = {"config": config, "steps": []}
        recorded_runs.append(record)
        return _SpyLogger(inner, record)

    monkeypatch.setattr(dtc, "create_logger", _spy_create_logger)

    # 1) Heuristic Stage-1 -> Stage-2 via full CLI resolver pipeline (resolve_puzzle/train/model)
    h_stage1_ckpt = tmp_path / "stage1_h.pkl"
    h_s1_kwargs = dataclasses.asdict(
        HeuristicTrainArgs(
            puzzle="n-puzzle-3",
            preset="diffusion_warmup",
            blueprint_override=(
                "backbone.initial_dim=16",
                "backbone.hidden_dim=16",
                "backbone.Res_N=1",
            ),
            steps=2,
            dataset_batch_size=32,
            dataset_minibatch_size=32,
            train_minibatch_size=16,
            k_max=4,
            key=11,
            multi_device=False,
            eval_count=0,
            accuracy_eval_count=0,
            logger="none",
            output_checkpoint=str(h_stage1_ckpt),
        )
    )
    h_s1_kwargs = resolve_puzzle(h_s1_kwargs, default_hard=True, use_seeds_flag=False)
    h_s1_kwargs = resolve_train(h_s1_kwargs, preset_category="heuristic_train")
    h_s1_kwargs = resolve_train_model(h_s1_kwargs, "heuristic")
    run_heuristic_training(**h_s1_kwargs)
    h_stage1_sha = compute_file_sha256(h_stage1_ckpt)

    h_stage2_out = tmp_path / "stage2_h.pkl"
    h_s2_kwargs = dataclasses.asdict(
        HeuristicTrainArgs(
            puzzle="n-puzzle-3",
            preset="td_from_warmup_davi",
            checkpoint=str(h_stage1_ckpt),
            steps=3,
            dataset_batch_size=32,
            dataset_minibatch_size=32,
            train_minibatch_size=16,
            k_max=4,
            key=11,
            multi_device=False,
            eval_count=0,
            accuracy_eval_count=3,
            logger="none",
            output_checkpoint=str(h_stage2_out),
        )
    )
    h_s2_kwargs = resolve_puzzle(h_s2_kwargs, default_hard=True, use_seeds_flag=False)
    h_s2_kwargs = resolve_train(h_s2_kwargs, preset_category="heuristic_train")
    h_s2_kwargs = resolve_train_model(h_s2_kwargs, "heuristic")
    assert h_s2_kwargs["continuation_plan"].checkpoint_sha256 == h_stage1_sha
    assert h_s2_kwargs["heuristic"].runtime_metadata["checkpoint_sha256"] == h_stage1_sha

    _, _, h_init_state = setup_train_state(
        h_s2_kwargs["heuristic"],
        h_s2_kwargs["train_options"],
        steps=3,
        one_iter_size=2,
        lr_step_offset=4,
    )
    for online_leaf, target_leaf in zip(
        jax.tree_util.tree_leaves((h_init_state.params, h_init_state.batch_stats)),
        jax.tree_util.tree_leaves((h_init_state.target_params, h_init_state.target_batch_stats)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(online_leaf), np.asarray(target_leaf))

    run_heuristic_training(**h_s2_kwargs)
    h_s2_rec = recorded_runs[-1]
    h_derived = h_s2_rec["config"]["derived_parameters"]
    assert h_derived["experiment_stage"] == "td_from_warmup"
    assert h_derived["log_step_offset"] == 2
    assert h_derived["lr_step_offset"] == 4
    assert h_derived["stage1_checkpoint_sha256"] == h_stage1_sha
    assert h_derived["stage1_checkpoint_path"] == str(h_stage1_ckpt)
    assert h_s2_rec["steps"] == sorted(h_s2_rec["steps"])
    assert sorted(set(h_s2_rec["steps"])) == [2, 3, 4, 5]

    h_stage2_final = NeuralHeuristic.from_checkpoint(puzzle, h_stage2_out)
    assert h_stage2_final.training_metadata is not None
    assert h_stage2_final.training_metadata.training_stage == "td_from_warmup"
    assert h_stage2_final.training_metadata.completed_steps == 5
    assert h_stage2_final.training_metadata.completed_grad_updates == 10

    # 2) QFunction with HLGHead Stage-1 -> Stage-2 via CLI resolver pipeline
    q_stage1_ckpt = tmp_path / "stage1_q_hlg.pkl"
    q_s1_kwargs = dataclasses.asdict(
        QFunctionTrainArgs(
            puzzle="n-puzzle-3",
            preset="diffusion_warmup",
            blueprint_override=(
                "backbone.initial_dim=16",
                "backbone.hidden_dim=16",
                "backbone.Res_N=1",
                "head.kind=hlg",
                "head.categorial_n=16",
                "head.vmin=-1.0",
                "head.vmax=15.0",
                "head.sigma=1.0",
            ),
            steps=2,
            dataset_batch_size=32,
            dataset_minibatch_size=32,
            train_minibatch_size=16,
            k_max=4,
            key=23,
            multi_device=False,
            eval_count=0,
            accuracy_eval_count=0,
            logger="none",
            output_checkpoint=str(q_stage1_ckpt),
        )
    )
    q_s1_kwargs = resolve_puzzle(q_s1_kwargs, default_hard=True, use_seeds_flag=False)
    q_s1_kwargs = resolve_train(q_s1_kwargs, preset_category="qfunction_train")
    q_s1_kwargs = resolve_train_model(q_s1_kwargs, "qfunction")
    run_qfunction_training(**q_s1_kwargs)
    q_stage1_sha = compute_file_sha256(q_stage1_ckpt)

    q_s2_kwargs = dataclasses.asdict(
        QFunctionTrainArgs(
            puzzle="n-puzzle-3",
            preset="td_from_warmup_qlearning",
            checkpoint=str(q_stage1_ckpt),
            steps=2,
            dataset_batch_size=32,
            dataset_minibatch_size=32,
            train_minibatch_size=16,
            k_max=4,
            key=23,
            multi_device=False,
            eval_count=0,
            accuracy_eval_count=2,
            logger="none",
        )
    )
    q_s2_kwargs = resolve_puzzle(q_s2_kwargs, default_hard=True, use_seeds_flag=False)
    q_s2_kwargs = resolve_train(q_s2_kwargs, preset_category="qfunction_train")
    q_s2_kwargs = resolve_train_model(q_s2_kwargs, "qfunction")
    assert q_s2_kwargs["qfunction"].blueprint.head.kind == "hlg"
    assert q_s2_kwargs["continuation_plan"].checkpoint_sha256 == q_stage1_sha
    run_qfunction_training(**q_s2_kwargs)
    q_s2_rec = recorded_runs[-1]
    q_derived = q_s2_rec["config"]["derived_parameters"]
    assert q_derived["experiment_stage"] == "td_from_warmup"
    assert q_derived["log_step_offset"] == 2
    assert q_derived["lr_step_offset"] == 4
    assert q_derived["stage1_checkpoint_sha256"] == q_stage1_sha
    assert q_s2_rec["steps"] == sorted(q_s2_rec["steps"])
    assert sorted(set(q_s2_rec["steps"])) == [2, 3, 4]
