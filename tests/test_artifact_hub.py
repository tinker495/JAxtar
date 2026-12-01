from __future__ import annotations

import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from puxle import SlidePuzzle
from safetensors.flax import save_file

from cli.options import (
    LocalCheckpointRef,
    RemoteCheckpointRef,
    resolve_benchmark,
    resolve_model_ref,
    resolve_puzzle,
    resolve_search_model,
    resolve_train_model,
)
from config import benchmark_bundles, puzzle_bundles
from config.pydantic_models import DistTrainOptions
from heuristic.neuralheuristic import NeuralHeuristic
from neural_util.artifact_hub import (
    download_artifact,
    load_checkpoint_manifest,
    parse_hf_uri,
)
from neural_util.blueprint import resolve_blueprint_for_puzzle
from neural_util.param_manager import load_params_with_metadata, save_params_with_metadata


def test_resolve_model_ref_three_way_priority_and_no_cwd_shadowing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Author: tinker495.

    Why: Verifies 3-way ``--model`` resolution (``hf://`` URI, explicit local path,
    manifest alias) and ensures a same-named file in CWD does not shadow aliases.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "conv").write_bytes(b"shadow")

    puzzle = SlidePuzzle(size=4)
    bundle = puzzle_bundles["n-puzzle"]

    remote_uri = resolve_model_ref(
        "hf://alice/models@0123456789abcdef0123456789abcdef01234567/np4/conv.safetensors",
        bundle,
        "n-puzzle",
        "heuristic",
        puzzle,
    )
    assert isinstance(remote_uri, RemoteCheckpointRef)
    assert remote_uri.alias is None
    assert remote_uri.repo_id == "alice/models"
    assert remote_uri.filename == "np4/conv.safetensors"

    local_ref = resolve_model_ref(
        "./local_model.safetensors", bundle, "n-puzzle", "heuristic", puzzle
    )
    assert isinstance(local_ref, LocalCheckpointRef)
    assert local_ref.path == Path("./local_model.safetensors")

    alias_ref = resolve_model_ref("conv", bundle, "n-puzzle", "heuristic", puzzle)
    assert isinstance(alias_ref, RemoteCheckpointRef)
    assert alias_ref.alias == "conv"
    manifest = load_checkpoint_manifest()
    expected = manifest.artifacts["n-puzzle-4/heuristic/conv"]
    assert alias_ref.repo_id == expected.repo_id
    assert alias_ref.filename == expected.filename
    assert alias_ref.revision == expected.revision


def test_parse_hf_uri_rejects_traversal_and_invalid_targets() -> None:
    """Author: tinker495.

    Why: Ensures the network-free ``hf://`` parser blocks path traversal,
    backslashes, leading slashes, dataset URIs, and non-safetensors files.
    """
    parsed = parse_hf_uri("hf://alice/jaxtar-models/heuristic/rubikscube/size3_resmlp.safetensors")
    assert parsed.repo_id == "alice/jaxtar-models"
    assert parsed.revision is None
    assert parsed.subpath == "heuristic/rubikscube/size3_resmlp.safetensors"

    for bad_uri in (
        "hf://alice/models/../secret.safetensors",
        "hf://alice/models/sub\\file.safetensors",
        "hf://alice/models//file.safetensors",
        "hf://datasets/alice/ds/file.safetensors",
        "hf://alice/models/weights.pkl",
        "hf://alice/models",
    ):
        with pytest.raises(ValueError):
            parse_hf_uri(bad_uri)


def test_safetensors_roundtrip_guards_and_required_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Author: tinker495.

    Why: Validates ``.safetensors`` round-trip preserves ``empty_collections`` and
    caller ``extra`` metadata while blocking missing headers, ``to_inference()``
    weights, and writes inside ``HF_HUB_CACHE``.
    """
    hf_cache = tmp_path / "hf_cache"
    hf_cache.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(hf_cache))

    puzzle = SlidePuzzle(size=4)
    blueprint = resolve_blueprint_for_puzzle("slidepuzzle/resmlp", (), puzzle)
    model = NeuralHeuristic.from_blueprint(puzzle, blueprint)

    ckpt_path = tmp_path / "heuristic.safetensors"
    model.save_model(str(ckpt_path), metadata={"run": "unit"})

    loaded = NeuralHeuristic.from_checkpoint(puzzle, ckpt_path)
    assert loaded.metadata["extra"] == {"run": "unit"}
    for actual, expected in zip(
        jax.tree_util.tree_leaves(loaded.params),
        jax.tree_util.tree_leaves(model.params),
        strict=True,
    ):
        assert jnp.array_equal(actual, expected)

    # Verify empty_collections round-trip via param_manager directly.
    empty_path = tmp_path / "with_empty.safetensors"
    tree_with_empty = {"params": {"w": jnp.array([1.0], dtype=jnp.float32)}, "empty_col": {}}
    save_params_with_metadata(
        str(empty_path),
        tree_with_empty,
        {
            "role": "heuristic",
            "blueprint": blueprint.model_dump(mode="json"),
            "puzzle": puzzle.export_metadata().to_dict(),
        },
    )
    restored_tree, _ = load_params_with_metadata(str(empty_path))
    assert restored_tree["empty_col"] == {}

    # Missing required metadata field in safetensors must fail before tensor use.
    bad_meta_path = tmp_path / "missing_role.safetensors"
    save_file(
        {"params/w": jnp.array([1.0], dtype=jnp.float32)},
        str(bad_meta_path),
        metadata={
            "schema_version": "1",
            "producer": "jaxtar",
            "format": "flax_safetensors",
            "metadata_json": json.dumps({"blueprint": {}, "puzzle": {}}),
        },
    )
    with pytest.raises(ValueError, match="role"):
        NeuralHeuristic.from_checkpoint(puzzle, bad_meta_path)

    # Writing inside HF_HUB_CACHE must fail.
    with pytest.raises(ValueError, match="HF_HUB_CACHE"):
        model.save_model(str(hf_cache / "models--org--repo" / "heuristic.safetensors"))

    # Saving after to_inference() (bfloat16 or AQT) must fail.
    inf_bf16 = NeuralHeuristic.from_checkpoint(puzzle, ckpt_path).to_inference(aqt_cfg=None)
    with pytest.raises(ValueError):
        inf_bf16.save_model(str(tmp_path / "bf16.safetensors"))

    inf_aqt = NeuralHeuristic.from_checkpoint(puzzle, ckpt_path).to_inference(aqt_cfg="int8")
    with pytest.raises(ValueError):
        inf_aqt.save_model(str(tmp_path / "aqt.safetensors"))


def test_benchmark_bundle_and_puzzle_args_size_normalize_manifest_key() -> None:
    """Author: tinker495.

    Why: Ensures ``BenchmarkBundle`` (``slide24-deepcubea``) and size-overridden
    ``--puzzle n-puzzle-4 --puzzle-args '{"size": 5}'`` both normalize to ``n-puzzle-5``.
    """
    bench_ctx = resolve_benchmark(
        {
            "benchmark_key": "slide24-deepcubea",
            "puzzle_key": None,
            "puzzle_args": "",
            "benchmark_args": "",
            "sample_ids": "",
            "sample_limit": None,
        }
    )
    bench_ref = resolve_model_ref(
        "default",
        bench_ctx["puzzle_bundle"],
        bench_ctx["puzzle_name"],
        "qfunction",
        bench_ctx["puzzle"],
    )
    assert isinstance(bench_ref, RemoteCheckpointRef)
    assert (
        bench_ref.filename
        == load_checkpoint_manifest().artifacts["n-puzzle-5/qfunction/default"].filename
    )

    puzzle_ctx = resolve_puzzle({"puzzle": "n-puzzle-4", "puzzle_args": '{"size": 5}'})
    override_ref = resolve_model_ref(
        "default",
        puzzle_ctx["puzzle_bundle"],
        puzzle_ctx["puzzle_name"],
        "qfunction",
        puzzle_ctx["puzzle"],
    )
    assert isinstance(override_ref, RemoteCheckpointRef)
    assert (
        override_ref.filename
        == load_checkpoint_manifest().artifacts["n-puzzle-5/qfunction/default"].filename
    )
    assert benchmark_bundles["slide24-deepcubea"].puzzle_name == "n-puzzle"


def test_distance_train_checkpoint_rejects_remote_and_warns_on_local_pkl(tmp_path: Path) -> None:
    """Author: tinker495.

    Why: Keeps ``distance-train --checkpoint`` restricted to local files while
    quarantining local ``.pkl`` checkpoints behind a ``DeprecationWarning``.
    """
    puzzle = SlidePuzzle(size=4)
    bundle = puzzle_bundles["n-puzzle"]
    train_options = DistTrainOptions()

    with pytest.raises(ValueError, match="local checkpoint"):
        resolve_train_model(
            {
                "blueprint": None,
                "blueprint_override": (),
                "checkpoint": "hf://alice/models/rubikscube/heuristic.safetensors",
                "puzzle_bundle": bundle,
                "puzzle": puzzle,
                "puzzle_name": "n-puzzle-4",
                "train_options": train_options,
            },
            "heuristic",
        )

    bp = resolve_blueprint_for_puzzle("slidepuzzle/resmlp", (), puzzle)
    model = NeuralHeuristic.from_blueprint(puzzle, bp)
    pkl_path = tmp_path / "legacy_heuristic.pkl"
    with open(pkl_path, "wb") as handle:
        pickle.dump(
            {
                "params": jax.device_get(model.params),
                "metadata": {
                    "blueprint": bp.model_dump(mode="json"),
                    "puzzle": puzzle.export_metadata().to_dict(),
                    "role": "heuristic",
                },
            },
            handle,
        )

    with pytest.warns(DeprecationWarning):
        out = resolve_train_model(
            {
                "blueprint": None,
                "blueprint_override": (),
                "checkpoint": str(pkl_path),
                "puzzle_bundle": bundle,
                "puzzle": puzzle,
                "puzzle_name": "n-puzzle-4",
                "train_options": train_options,
            },
            "heuristic",
        )
    assert out["heuristic"].runtime_metadata["artifact_format"] == "pkl"


def test_offline_cache_hit_miss_unpinned_warning_and_runtime_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Author: tinker495.

    Why: Verifies ``HF_HUB_OFFLINE=1`` cache hit vs miss (``FileNotFoundError``),
    unpinned ``@revision`` warning, and runtime provenance telemetry on loaded models.
    """
    puzzle = SlidePuzzle(size=4)
    bp = resolve_blueprint_for_puzzle("slidepuzzle/conv", (), puzzle)
    model = NeuralHeuristic.from_blueprint(puzzle, bp)

    sha = "a" * 40
    cached_file = (
        tmp_path / "hub" / "models--alice--jaxtar-models" / "snapshots" / sha / "conv.safetensors"
    )
    model.save_model(str(cached_file))

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **kwargs: str(cached_file),
    )

    with pytest.warns(UserWarning, match=sha):
        ctx = resolve_search_model(
            {
                "model": "hf://alice/jaxtar-models/conv.safetensors",
                "neural": True,
                "use_quantize": False,
                "quant_type": "int8",
                "puzzle_bundle": puzzle_bundles["n-puzzle-4"],
                "puzzle": puzzle,
                "puzzle_name": "n-puzzle-4",
            },
            "heuristic",
            is_benchmark=False,
        )

    runtime = ctx["heuristic"].display_metadata()["runtime"]
    assert runtime["model_source"] == "hf:alice/jaxtar-models/conv.safetensors"
    assert runtime["artifact_format"] == "safetensors"
    assert runtime["resolved_revision"] == sha

    def raise_offline_miss(**kwargs):
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", raise_offline_miss)
    with pytest.raises(FileNotFoundError, match="HF_HUB_OFFLINE=1"):
        download_artifact("alice/jaxtar-models", "conv.safetensors", sha)
