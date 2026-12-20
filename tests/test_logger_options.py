"""Logger identifier and backend propagation specifications requested and approved by tinker495."""

from __future__ import annotations

import dataclasses
import types
from pathlib import Path

import pytest
from pydantic import ValidationError

from cli.options import HeuristicTrainArgs, resolve_train
from config.pydantic_models import DistTrainOptions
from helpers.logger import create_logger
from tests.conftest import FakeLoggerBackend


# Author: tinker495.
# logger_project and run_name become part of local runs/ directory paths as well as
# W&B/Aim identifiers. The config boundary must normalize outer whitespace on valid
# experiment slugs (including dots/hyphens/underscores) and fail fast on empty strings,
# path traversal tokens, path separators, or any Unicode Cc control character.
def test_logger_identifier_validation_strips_valid_and_rejects_unsafe_values() -> None:
    opts = DistTrainOptions(
        logger_project="  jaxtar-train-bundle-20261207  ",
        run_name="  pr176-dbs-0.5-0.1  ",
    )
    assert opts.logger_project == "jaxtar-train-bundle-20261207"
    assert opts.run_name == "pr176-dbs-0.5-0.1"

    unsafe_values = (
        "",
        "   ",
        ".",
        "..",
        "a/b",
        "a\\b",
        "foo..bar",
        "nul\x00char",
        "line\nbreak",
        "del\x7fchar",
        "c1\x85char",
    )
    for field_name in ("logger_project", "run_name"):
        for bad_value in unsafe_values:
            with pytest.raises(ValidationError):
                DistTrainOptions(**{field_name: bad_value})


# Author: tinker495.
# All training loggers must share one uniform project/run_name contract so switching
# between wandb, aim, tensorboard, and none keeps local runs/ prefixes and remote
# experiment/run labels aligned without reading legacy untyped config dict hooks.
def test_create_logger_propagates_project_and_run_name_across_backends(
    fake_logger_backends: FakeLoggerBackend,
) -> None:
    legacy_config = {
        "run_name": "stale-config-name",
        "wandb_group": "stale-group",
        "wandb_job_type": "stale-job",
    }

    wl_named = create_logger("wandb", "bundle-proj", legacy_config, run_name="arm-1")
    assert fake_logger_backends.wandb_inits[-1]["project"] == "bundle-proj"
    assert fake_logger_backends.wandb_inits[-1]["name"] == "arm-1"
    assert "group" not in fake_logger_backends.wandb_inits[-1]
    assert "job_type" not in fake_logger_backends.wandb_inits[-1]
    assert Path(wl_named.log_dir).name.startswith("bundle-proj_arm-1_")

    wl_unnamed = create_logger("wandb", "bundle-proj", legacy_config)
    assert fake_logger_backends.wandb_inits[-1]["project"] == "bundle-proj"
    assert "name" not in fake_logger_backends.wandb_inits[-1]
    assert Path(wl_unnamed.log_dir).name.startswith("bundle-proj_")
    assert not Path(wl_unnamed.log_dir).name.startswith("bundle-proj_stale")

    al_named = create_logger("aim", "aim-proj", {}, run_name="arm-2")
    assert fake_logger_backends.aim_runs[-1].experiment == "aim-proj"
    assert fake_logger_backends.aim_runs[-1].name == "arm-2"
    assert Path(al_named.log_dir).name.startswith("aim-proj_arm-2_")

    al_unnamed = create_logger("aim", "aim-proj", {})
    assert fake_logger_backends.aim_runs[-1].experiment == "aim-proj"
    assert fake_logger_backends.aim_runs[-1].name is None
    assert Path(al_unnamed.log_dir).name.startswith("aim-proj_")

    tb_logger = create_logger("tensorboard", "tb-proj", {}, run_name="arm-3")
    assert Path(tb_logger.log_dir).name.startswith("tb-proj_arm-3_")
    assert fake_logger_backends.tb_dirs[-1] == tb_logger.log_dir

    noop_logger = create_logger("none", "noop-proj", {}, run_name="arm-4")
    assert Path(noop_logger.log_dir).name.startswith("noop-proj_arm-4_")


# Author: tinker495.
# CLI resolution must preserve explicit --logger-project and --run-name overrides on top
# of training presets (such as diffusion_distance_warmup_davi) and reject invalid labels
# before training starts.
def test_resolve_train_wires_logger_project_and_run_name_overrides() -> None:
    bundle = types.SimpleNamespace(k_max=26)

    valid_kwargs = dataclasses.asdict(
        HeuristicTrainArgs(
            preset="diffusion_distance_warmup_davi",
            logger="wandb",
            logger_project="jaxtar-train-bundle-20261207",
            run_name="baseline",
        )
    )
    valid_kwargs["puzzle_bundle"] = bundle
    resolved = resolve_train(valid_kwargs, preset_category="heuristic_train")
    train_opts = resolved["train_options"]
    assert train_opts.logger == "wandb"
    assert train_opts.logger_project == "jaxtar-train-bundle-20261207"
    assert train_opts.run_name == "baseline"

    bad_kwargs = dataclasses.asdict(
        HeuristicTrainArgs(
            preset="diffusion_distance_warmup_davi",
            logger_project="../escape",
        )
    )
    bad_kwargs["puzzle_bundle"] = bundle
    with pytest.raises(ValidationError):
        resolve_train(bad_kwargs, preset_category="heuristic_train")
