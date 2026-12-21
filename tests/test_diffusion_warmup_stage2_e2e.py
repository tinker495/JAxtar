"""Stage-2 TD continuation end-to-end integration specs approved by tinker495.

Author: tinker495.
Split out of test_diffusion_warmup_stage2.py so Stage-2 unit/schedule/guard contracts stay
focused and fast while preserving the full Stage-1 -> Stage-2 Heuristic and QFunction(HLGHead)
continuation contract intact.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import jax
import matplotlib
import numpy as np
import pytest
from puxle import SlidePuzzle

from cli.options import (
    HeuristicTrainArgs,
    QFunctionTrainArgs,
    resolve_puzzle,
    resolve_train,
    resolve_train_model,
)
from cli.train_commands.dist_train_command import (
    run_heuristic_training,
    run_qfunction_training,
)
from cli.train_commands.train_session import setup_train_state
from helpers.util import compute_file_sha256
from heuristic.neuralheuristic.neuralheuristic_base import NeuralHeuristic

matplotlib.use("Agg")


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
