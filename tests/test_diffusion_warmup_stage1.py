"""Stage-1 diffusion warmup checkpoint, lineage metadata, and safety guard specs approved by tinker495."""

from __future__ import annotations

import dataclasses
import pickle
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import ValidationError
from puxle import SlidePuzzle

from cli.options import HeuristicTrainArgs, resolve_train, validate_output_checkpoint_path
from cli.train_commands.dist_train_command import run_heuristic_training
from cli.train_commands.train_session import init_train_key
from config import train_presets
from config.pydantic_models import DistTrainOptions, PuzzleOptions
from heuristic.neuralheuristic.neuralheuristic_base import NeuralHeuristic
from neural_util.blueprint import resolve_blueprint_for_puzzle
from neural_util.param_manager import (
    TRAINING_METADATA_FIELDS,
    CheckpointTrainingMetadata,
    save_params_with_metadata,
)


def _tiny_slidepuzzle_heuristic() -> tuple[SlidePuzzle, NeuralHeuristic]:
    puzzle = SlidePuzzle(size=3)
    bp = resolve_blueprint_for_puzzle(
        "slidepuzzle/resmlp",
        ("backbone.initial_dim=16", "backbone.hidden_dim=16", "backbone.Res_N=1"),
        puzzle,
    )
    return puzzle, NeuralHeuristic.from_blueprint(puzzle, bp)


# Author: tinker495.
# Stage-1 checkpoints must persist all 14 lineage fields via save_model and restore them
# losslessly via from_checkpoint/display_metadata, while legacy checkpoints lacking those
# keys must still load without error and expose training_metadata=None.
def test_checkpoint_lineage_metadata_roundtrip_and_legacy_compatibility(tmp_path: Path) -> None:
    puzzle, model = _tiny_slidepuzzle_heuristic()
    expected = CheckpointTrainingMetadata(
        training_stage="diffusion_warmup",
        completed_steps=500,
        completed_grad_updates=1_024_000,
        lr_at_end=3.5823e-4,
        dataset_batch_size=8192 * 8 * 256,
        train_minibatch_size=8192,
        replay_ratio=1,
        k_max=26,
        using_hindsight_target=False,
        sampling_non_backtracking_steps=1,
        diffusion_cap_slack=0.2,
        temperature=0.33,
        git_commit="abc123def456",
        resolved_seed=42,
    )

    ckpt_path = tmp_path / "stage1_warmup.pkl"
    model.save_model(str(ckpt_path), training_metadata=expected)
    loaded = NeuralHeuristic.from_checkpoint(puzzle, ckpt_path)

    assert loaded.training_metadata == expected
    displayed = loaded.display_metadata()
    for field_name in TRAINING_METADATA_FIELDS:
        assert field_name in loaded.metadata
        assert displayed[field_name] == getattr(expected, field_name)

    # Legacy checkpoint without any training lineage keys must load cleanly.
    legacy_path = tmp_path / "legacy_plain.pkl"
    model.save_model(str(legacy_path))
    loaded_legacy = NeuralHeuristic.from_checkpoint(puzzle, legacy_path)
    assert loaded_legacy.training_metadata is None
    assert "training_stage" not in loaded_legacy.metadata

    # Corrupted field type in metadata must fail fast on load.
    bad_path = tmp_path / "bad_meta.pkl"
    model.save_model(str(bad_path), metadata={"completed_steps": "not-an-int"})
    with pytest.raises(ValueError, match="completed_steps"):
        NeuralHeuristic.from_checkpoint(puzzle, bad_path)


# Author: tinker495.
# Checkpoint writes must be atomic (same-directory temp file + os.replace) so a failed
# serialization never corrupts an existing checkpoint or leaves temporary files behind,
# and deterministic output paths must fail before training unless overwrite is explicitly set.
def test_atomic_save_preserves_existing_file_and_no_clobber_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "shared_stage1.pkl"
    save_params_with_metadata(
        str(target), {"w": np.array([1.0], dtype=np.float32)}, {"role": "heuristic"}
    )
    original_bytes = target.read_bytes()

    def _failing_dump(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(pickle, "dump", _failing_dump)
    with pytest.raises(OSError, match="simulated disk write failure"):
        save_params_with_metadata(
            str(target), {"w": np.array([2.0], dtype=np.float32)}, {"role": "heuristic"}
        )

    assert target.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [target]

    # Boundary no-clobber guard rejects existing files and directories before training starts.
    with pytest.raises(FileExistsError, match="overwrite-checkpoint"):
        validate_output_checkpoint_path(str(target), overwrite=False)
    assert validate_output_checkpoint_path(str(target), overwrite=True) == target

    with pytest.raises(IsADirectoryError):
        validate_output_checkpoint_path(str(tmp_path), overwrite=True)

    bundle = types.SimpleNamespace(k_max=26)
    cli_kwargs = dataclasses.asdict(
        HeuristicTrainArgs(
            preset="diffusion_warmup",
            output_checkpoint=str(target),
        )
    )
    cli_kwargs["puzzle_bundle"] = bundle
    with pytest.raises(FileExistsError, match="overwrite-checkpoint"):
        resolve_train(cli_kwargs, preset_category="heuristic_train")

    cli_kwargs_overwrite = dataclasses.asdict(
        HeuristicTrainArgs(
            preset="diffusion_warmup",
            output_checkpoint=str(target),
            overwrite_checkpoint=True,
        )
    )
    cli_kwargs_overwrite["puzzle_bundle"] = bundle
    resolved = resolve_train(cli_kwargs_overwrite, preset_category="heuristic_train")
    assert resolved["train_options"].output_checkpoint == str(target)
    assert resolved["train_options"].overwrite_checkpoint is True


# Author: tinker495.
# key=0 must materialize and return a concrete resolved_seed so Stage-1/Stage-2 runs remain
# reproducible, while fixed keys must pass through unchanged; existing 5 training presets
# must remain unchanged and diffusion_warmup must match the first warmup_ratio=0.4 segment.
def test_resolved_seed_and_preset_invariants() -> None:
    fixed_key, fixed_seed = init_train_key(DistTrainOptions(key=42))
    assert fixed_seed == 42
    np.testing.assert_array_equal(np.asarray(fixed_key), np.asarray(jax.random.PRNGKey(42)))

    random_key, random_seed = init_train_key(DistTrainOptions(key=0))
    assert isinstance(random_seed, int)
    assert 0 <= random_seed < 1_000_000
    np.testing.assert_array_equal(
        np.asarray(random_key), np.asarray(jax.random.PRNGKey(random_seed))
    )

    h_presets = train_presets["heuristic_train"]
    q_presets = train_presets["qfunction_train"]

    # Existing presets remain unmodified.
    assert h_presets["davi"] == DistTrainOptions()
    assert q_presets["qlearning"] == DistTrainOptions()
    assert h_presets["diffusion_distance"].steps == 1250
    assert h_presets["diffusion_distance"].label == "diffusion"
    assert h_presets["diffusion_distance_warmup_davi"].steps == 1250
    assert h_presets["diffusion_distance_warmup_davi"].label == "warmup_td"
    assert h_presets["diffusion_distance_warmup_davi"].warmup_ratio == 0.4
    assert q_presets["diffusion_distance_warmup_qlearning"].steps == 1250
    assert q_presets["diffusion_distance_warmup_qlearning"].label == "warmup_td"
    assert q_presets["diffusion_distance_warmup_qlearning"].warmup_ratio == 0.4

    # New Stage-1 diffusion_warmup preset mirrors the warmup_ratio=0.4 diffusion phase.
    for preset_map in (h_presets, q_presets):
        stage1 = preset_map["diffusion_warmup"]
        integrated = (
            h_presets["diffusion_distance_warmup_davi"]
            if preset_map is h_presets
            else q_presets["diffusion_distance_warmup_qlearning"]
        )
        assert stage1.steps == int(integrated.steps * integrated.warmup_ratio)
        assert stage1.dataset_batch_size == integrated.dataset_batch_size
        assert stage1.dataset_minibatch_size == integrated.dataset_minibatch_size
        assert stage1.train_minibatch_size == integrated.train_minibatch_size
        assert stage1.update_interval == integrated.update_interval
        assert stage1.label == "diffusion"
        assert stage1.experiment_stage == "diffusion_warmup"
        assert stage1.eval_count == 2
        assert stage1.accuracy_eval_count == 10

    with pytest.raises(ValidationError, match="save_warmup_checkpoint"):
        DistTrainOptions(label="td", save_warmup_checkpoint=True)
    with pytest.raises(ValidationError, match="diffusion_warmup"):
        DistTrainOptions(experiment_stage="diffusion_warmup", label="td")


# Author: tinker495.
# Running warmup_td with --save-warmup-checkpoint must save a pure diffusion checkpoint
# immediately after the final warmup target sync (before TD step 0) whose weights are not
# contaminated by subsequent TD updates, whereas leaving the option off must not emit it.
# Stage-1 diffusion_warmup with --output-checkpoint must save the deterministic checkpoint
# with resolved_seed and Stage-1 lineage metadata.
def test_warmup_boundary_uncontaminated_and_stage1_output_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    puzzle, model = _tiny_slidepuzzle_heuristic()
    init_params = jax.tree.map(jnp.copy, model.params)
    captured_configs: list[dict[str, Any]] = []

    import cli.train_commands.dist_train_command as dtc

    orig_create_logger = dtc.create_logger

    def _spy_create_logger(logger_type: str, log_dir_base: str, config: dict[str, Any], **kw: Any):
        captured_configs.append(config)
        return orig_create_logger(logger_type, log_dir_base, config, **kw)

    monkeypatch.setattr(dtc, "create_logger", _spy_create_logger)

    # 1) warmup_td with save_warmup_checkpoint=True saves pure diffusion weights before TD step 0.
    train_opts_boundary = DistTrainOptions(
        steps=4,
        dataset_batch_size=32,
        dataset_minibatch_size=32,
        train_minibatch_size=16,
        update_interval=2,
        label="warmup_td",
        warmup_ratio=0.5,
        save_warmup_checkpoint=True,
        key=0,
        multi_device=False,
        eval_count=0,
        accuracy_eval_count=0,
        logger="none",
        logger_project="test-dw1",
        run_name="boundary-on",
    )
    run_heuristic_training(
        puzzle=puzzle,
        puzzle_opts=PuzzleOptions(puzzle="n-puzzle-3"),
        heuristic=model,
        puzzle_name="n-puzzle-3",
        puzzle_bundle=types.SimpleNamespace(eval_benchmark=None),
        train_options=train_opts_boundary,
        k_max=4,
        heuristic_config=model.blueprint.model_dump(mode="json"),
    )
    resolved_seed = captured_configs[-1]["derived_parameters"]["resolved_seed"]
    assert isinstance(resolved_seed, int)
    assert 0 <= resolved_seed < 1_000_000

    run_dirs = sorted((tmp_path / "runs").glob("test-dw1_boundary-on_*"))
    assert len(run_dirs) == 1
    boundary_path = run_dirs[0] / "heuristic_warmup_boundary.pkl"
    final_path = run_dirs[0] / "heuristic_final.pkl"
    assert boundary_path.is_file()
    assert final_path.is_file()

    boundary_model = NeuralHeuristic.from_checkpoint(puzzle, boundary_path)
    final_model = NeuralHeuristic.from_checkpoint(puzzle, final_path)
    assert boundary_model.training_metadata is not None
    assert boundary_model.training_metadata.training_stage == "diffusion_warmup"
    assert boundary_model.training_metadata.completed_steps == 2
    assert boundary_model.training_metadata.completed_grad_updates == 4
    assert boundary_model.training_metadata.resolved_seed == resolved_seed
    assert boundary_model.training_metadata.k_max == 4

    # Existing integrated warmup_td final checkpoint schema stays untouched (no Stage-1 lineage keys).
    assert final_model.training_metadata is None

    # Boundary weights must differ from post-TD final weights (proving TD updates happened after).
    max_diff = max(
        float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        for a, b in zip(
            jax.tree_util.tree_leaves(boundary_model.params),
            jax.tree_util.tree_leaves(final_model.params),
            strict=True,
        )
    )
    assert max_diff > 0.0

    # 2) Default warmup_td (save_warmup_checkpoint=False) must NOT create warmup_boundary.pkl.
    model.params = jax.tree.map(jnp.copy, init_params)
    run_heuristic_training(
        puzzle=puzzle,
        puzzle_opts=PuzzleOptions(puzzle="n-puzzle-3"),
        heuristic=model,
        puzzle_name="n-puzzle-3",
        puzzle_bundle=types.SimpleNamespace(eval_benchmark=None),
        train_options=train_opts_boundary.model_copy(
            update={"save_warmup_checkpoint": False, "run_name": "boundary-off", "key": 7}
        ),
        k_max=4,
        heuristic_config=model.blueprint.model_dump(mode="json"),
    )
    run_dirs_off = sorted((tmp_path / "runs").glob("test-dw1_boundary-off_*"))
    assert len(run_dirs_off) == 1
    assert not (run_dirs_off[0] / "heuristic_warmup_boundary.pkl").exists()

    # 3) Stage-1 diffusion_warmup with --output-checkpoint and the SAME resolved_seed must
    # reproduce the exact pure diffusion boundary weights (proving zero TD contamination).
    model.params = jax.tree.map(jnp.copy, init_params)
    det_out = tmp_path / "artifacts" / "stage1_deterministic.pkl"
    stage1_opts = train_presets["heuristic_train"]["diffusion_warmup"].model_copy(
        update={
            "steps": 2,
            "dataset_batch_size": 32,
            "dataset_minibatch_size": 32,
            "train_minibatch_size": 16,
            "update_interval": 2,
            "key": resolved_seed,
            "multi_device": False,
            "eval_count": 0,
            "accuracy_eval_count": 0,
            "logger": "none",
            "logger_project": "test-dw1",
            "run_name": "stage1-det",
            "output_checkpoint": str(det_out),
        }
    )
    run_heuristic_training(
        puzzle=puzzle,
        puzzle_opts=PuzzleOptions(puzzle="n-puzzle-3"),
        heuristic=model,
        puzzle_name="n-puzzle-3",
        puzzle_bundle=types.SimpleNamespace(eval_benchmark=None),
        train_options=stage1_opts,
        k_max=4,
        heuristic_config=model.blueprint.model_dump(mode="json"),
    )
    assert det_out.is_file()
    loaded_det = NeuralHeuristic.from_checkpoint(puzzle, det_out)
    assert loaded_det.training_metadata is not None
    assert loaded_det.training_metadata.training_stage == "diffusion_warmup"
    assert loaded_det.training_metadata.completed_steps == 2
    assert loaded_det.training_metadata.completed_grad_updates == 4
    assert loaded_det.training_metadata.resolved_seed == resolved_seed
    assert loaded_det.training_metadata.k_max == 4
    assert loaded_det.training_metadata.using_hindsight_target is False

    for boundary_leaf, stage1_leaf in zip(
        jax.tree_util.tree_leaves(boundary_model.params),
        jax.tree_util.tree_leaves(loaded_det.params),
        strict=True,
    ):
        np.testing.assert_allclose(
            np.asarray(boundary_leaf), np.asarray(stage1_leaf), rtol=1e-5, atol=1e-5
        )
