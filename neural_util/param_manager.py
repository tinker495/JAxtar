from __future__ import annotations

import json
import os
import tempfile
import warnings
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import safetensors
from flax.core.frozen_dict import FrozenDict, freeze, unfreeze
from flax.traverse_util import empty_node, flatten_dict, unflatten_dict
from safetensors import safe_open
from safetensors.flax import save_file

from neural_util.artifact_hub import is_path_in_hf_cache
from neural_util.dtypes import PARAM_DTYPE

CHECKPOINT_SCHEMA_VERSION = "1"
CHECKPOINT_PRODUCER = "jaxtar"
CHECKPOINT_FORMAT = "flax_safetensors"


def _validate_tree_keys_no_slash(tree: Any, prefix: str = "") -> None:
    if not isinstance(tree, Mapping):
        return
    for key, value in tree.items():
        if not isinstance(key, str):
            raise ValueError(
                f"Checkpoint parameter keys must be strings, got {type(key).__name__} at '{prefix}'."
            )
        if "/" in key:
            raise ValueError(
                f"Checkpoint parameter key {key!r} at '{prefix}' must not contain '/'."
            )
        next_prefix = f"{prefix}/{key}" if prefix else key
        _validate_tree_keys_no_slash(value, next_prefix)


def save_params_with_metadata(path: str, params: Any, metadata: Dict[str, Any]) -> None:
    """Atomically save canonical float32 model parameters and metadata to ``.safetensors``."""
    target = Path(path).expanduser()
    if target.suffix != ".safetensors":
        raise ValueError(f"Checkpoints must be saved with '.safetensors' suffix, got '{target}'.")
    if is_path_in_hf_cache(target):
        raise ValueError(f"Refusing to write checkpoint inside read-only HF_HUB_CACHE: '{target}'.")

    unfrozen = unfreeze(params)
    if not isinstance(unfrozen, Mapping) or not unfrozen:
        raise ValueError("Model parameters must be a non-empty mapping before saving.")
    if "aqt" in unfrozen:
        raise ValueError(
            "Refusing to save serving parameters containing the 'aqt' collection; "
            "save canonical float32 training weights before calling to_inference()."
        )
    _validate_tree_keys_no_slash(unfrozen)

    flat = flatten_dict(dict(unfrozen), sep="/", keep_empty_nodes=True)
    empty_collections = sorted(k for k, v in flat.items() if v is empty_node)
    tensors: dict[str, Any] = {}
    for key, value in flat.items():
        if value is empty_node:
            continue
        if not isinstance(value, (jax.Array, np.ndarray)):
            raise ValueError(
                f"Checkpoint leaf '{key}' is not a tensor/array: {type(value).__name__}."
            )
        if jnp.issubdtype(value.dtype, jnp.floating):
            if value.dtype != PARAM_DTYPE:
                raise ValueError(
                    f"Refusing to save non-canonical floating dtype {value.dtype} for '{key}'; "
                    f"expected {PARAM_DTYPE}."
                )
            if not bool(jnp.all(jnp.isfinite(value))):
                raise ValueError(f"Checkpoint tensor '{key}' contains NaN or Inf values.")
        tensors[key] = value

    if not tensors:
        raise ValueError("Refusing to save checkpoint with zero tensor leaves.")

    metadata_payload = dict(metadata)
    metadata_payload["empty_collections"] = empty_collections
    metadata_payload["timestamp"] = datetime.now().isoformat()
    header = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "producer": CHECKPOINT_PRODUCER,
        "format": CHECKPOINT_FORMAT,
        "metadata_json": json.dumps(metadata_payload, allow_nan=False),
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(tensors, tmp_path, metadata=header)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_legacy_pickle(path: str) -> Tuple[Any, Dict[str, Any]]:
    import pickle  # Lazy import so remote/safetensors paths never import pickle.

    try:
        with open(path, "rb") as f:
            loaded_content = pickle.load(f)
    except (pickle.PickleError, EOFError) as exc:
        raise ValueError(f"Corrupt or unreadable checkpoint '{path}': {exc}") from exc

    if isinstance(loaded_content, dict) and "metadata" in loaded_content:
        return loaded_content.get("params", None), loaded_content.get("metadata", {}) or {}
    if isinstance(loaded_content, dict) and loaded_content:
        return loaded_content, {}
    raise ValueError(f"Unrecognized or invalid checkpoint format in '{path}'.")


def load_params_with_metadata(
    path: str,
    *,
    allow_legacy_pickle: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Load model parameters and metadata from ``.safetensors`` (or quarantined local ``.pkl``)."""
    source = Path(path)
    if source.suffix == ".pkl":
        if not allow_legacy_pickle:
            raise ValueError(
                f"Refusing to load '.pkl' checkpoint '{source}' without explicit local legacy mode."
            )
        warnings.warn(
            f"Loading legacy local '.pkl' checkpoint '{source}' is deprecated and will be "
            "removed in a follow-up release; re-save it as '.safetensors'.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _load_legacy_pickle(path)

    try:
        with safe_open(source, framework="flax") as handle:
            header = handle.metadata() or {}
            if header.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported checkpoint schema_version in '{source}': "
                    f"{header.get('schema_version')!r}"
                )
            if header.get("producer") != CHECKPOINT_PRODUCER:
                raise ValueError(
                    f"Unexpected checkpoint producer in '{source}': {header.get('producer')!r}"
                )
            if header.get("format") != CHECKPOINT_FORMAT:
                raise ValueError(
                    f"Unsupported checkpoint format in '{source}': {header.get('format')!r}"
                )
            raw_meta = header.get("metadata_json")
            if not raw_meta:
                raise ValueError(f"Checkpoint '{source}' is missing 'metadata_json'.")
            parsed_meta = json.loads(raw_meta)
            if not isinstance(parsed_meta, dict):
                raise ValueError(f"Checkpoint '{source}' metadata_json must decode to an object.")
            for required_key in ("role", "blueprint", "puzzle"):
                if parsed_meta.get(required_key) is None:
                    raise ValueError(
                        f"Checkpoint '{source}' is missing required metadata field '{required_key}'."
                    )

            keys = list(handle.keys())
            if not keys:
                raise ValueError(f"Checkpoint '{source}' contains no tensors.")
            tensors: dict[str, Any] = {key: handle.get_tensor(key) for key in keys}
    except safetensors.SafetensorError as exc:
        raise ValueError(f"Corrupt or unreadable checkpoint '{source}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON metadata in checkpoint '{source}': {exc}") from exc

    empty_collections = parsed_meta.pop("empty_collections", [])
    if not isinstance(empty_collections, list) or not all(
        isinstance(item, str) for item in empty_collections
    ):
        raise ValueError(f"Invalid 'empty_collections' metadata in '{source}'.")
    parsed_meta.pop("timestamp", None)

    for empty_key in empty_collections:
        tensors[empty_key] = empty_node

    return unflatten_dict(tensors, sep="/"), parsed_meta


def merge_params(new_params: Any, old_params: Any) -> Any:
    """
    Merges old_params into new_params.
    Values in old_params take precedence.
    Structure/keys present in new_params but missing in old_params are preserved (new values).
    Useful for initializing new model components (e.g. AQT) while keeping trained weights.
    """
    if old_params is None:
        return new_params

    target = unfreeze(new_params) if isinstance(new_params, FrozenDict) else new_params
    source = unfreeze(old_params) if isinstance(old_params, FrozenDict) else old_params

    def adapt_legacy_resblock_keys(target_tree: Any, source_tree: Any) -> Any:
        if not isinstance(target_tree, dict) or not isinstance(source_tree, dict):
            return source_tree

        target_flat = flatten_dict(target_tree)
        source_flat = flatten_dict(source_tree)
        remapped_flat = {}

        for key, value in source_flat.items():
            new_key = key
            if key not in target_flat:
                if len(key) >= 3 and key[-2] == "BatchNorm_1" and key[-3].startswith("ResBlock_"):
                    candidate = key[:-2] + ("MLP_0", "BatchNorm_0", key[-1])
                    if candidate in target_flat:
                        new_key = candidate
                elif len(key) >= 3 and key[-2] == "Dense_1" and key[-3].startswith("ResBlock_"):
                    candidate = key[:-2] + ("MLP_0", "Dense_0", key[-1])
                    if candidate in target_flat:
                        new_key = candidate
            remapped_flat[new_key] = value

        return unflatten_dict(remapped_flat)

    source = adapt_legacy_resblock_keys(target, source)

    def validate_structure(d1, d2, path=""):
        is_d1_dict = isinstance(d1, dict)
        is_d2_dict = isinstance(d2, dict)

        if is_d1_dict != is_d2_dict:
            raise ValueError(f"Structure mismatch at '{path}': Type mismatch (Dict vs Leaf).")

        if is_d1_dict:
            d1_keys = set(d1.keys())
            d2_keys = set(d2.keys())
            if d1_keys != d2_keys:
                missing = d1_keys - d2_keys
                extra = d2_keys - d1_keys
                raise ValueError(
                    f"Structure mismatch at '{path}': Keys do not match.",
                    f"Missing in Old: {missing}, Extra in Old: {extra}",
                )

            for k in d1_keys:
                new_path = f"{path}.{k}" if path else k
                validate_structure(d1[k], d2[k], new_path)

    def recursive_update(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                recursive_update(d[k], v)
            else:
                d[k] = v
        return d

    if isinstance(target, dict) and isinstance(source, dict):
        validate_structure(target, source)
        merged = recursive_update(target, source)
    else:
        merged = source

    return freeze(merged)


def align_params_dtype(params: Any, target_dtype: Any = PARAM_DTYPE) -> Any:
    """
    Recursively aligns the dtype of all leaf nodes in the params tree to target_dtype.
    Useful when loading parameters saved in a different dtype (e.g. float32)
    into a model expecting a specific dtype (e.g. bfloat16).
    """
    if params is None:
        return None

    def _cast_leaf(x):
        if hasattr(x, "dtype") and x.dtype != target_dtype:
            if jnp.issubdtype(x.dtype, jnp.floating):
                return x.astype(target_dtype)
        return x

    return jax.tree_util.tree_map(_cast_leaf, params)
