import math
import os
import pickle
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.core.frozen_dict import FrozenDict, freeze, unfreeze
from flax.traverse_util import flatten_dict, unflatten_dict

from neural_util.dtypes import INFERENCE_PARAM_DTYPE, PARAM_DTYPE

TRAINING_METADATA_FIELDS: tuple[str, ...] = (
    "training_stage",
    "completed_steps",
    "completed_grad_updates",
    "lr_at_end",
    "dataset_batch_size",
    "train_minibatch_size",
    "replay_ratio",
    "k_max",
    "using_hindsight_target",
    "sampling_non_backtracking_steps",
    "diffusion_cap_slack",
    "temperature",
    "git_commit",
    "resolved_seed",
)


def _parse_optional_str(metadata: Mapping[str, Any], key: str) -> str | None:
    value = metadata.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"Checkpoint metadata '{key}' must be a string, got {type(value).__name__}."
        )
    return value


def _parse_optional_int(metadata: Mapping[str, Any], key: str) -> int | None:
    value = metadata.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Checkpoint metadata '{key}' must be an int, got {type(value).__name__}.")
    return int(value)


def _parse_optional_float(metadata: Mapping[str, Any], key: str) -> float | None:
    value = metadata.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Checkpoint metadata '{key}' must be a float, got {type(value).__name__}."
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Checkpoint metadata '{key}' must be finite, got {value!r}.")
    return fval


def _parse_optional_bool(metadata: Mapping[str, Any], key: str) -> bool | None:
    value = metadata.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"Checkpoint metadata '{key}' must be a bool, got {type(value).__name__}.")
    return value


@dataclass(frozen=True)
class CheckpointTrainingMetadata:
    """Optional training-stage and lineage metadata persisted in distance checkpoints."""

    training_stage: str | None = None
    completed_steps: int | None = None
    completed_grad_updates: int | None = None
    lr_at_end: float | None = None
    dataset_batch_size: int | None = None
    train_minibatch_size: int | None = None
    replay_ratio: int | None = None
    k_max: int | None = None
    using_hindsight_target: bool | None = None
    sampling_non_backtracking_steps: int | None = None
    diffusion_cap_slack: float | None = None
    temperature: float | None = None
    git_commit: str | None = None
    resolved_seed: int | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        fields = {
            "training_stage": self.training_stage,
            "completed_steps": self.completed_steps,
            "completed_grad_updates": self.completed_grad_updates,
            "lr_at_end": self.lr_at_end,
            "dataset_batch_size": self.dataset_batch_size,
            "train_minibatch_size": self.train_minibatch_size,
            "replay_ratio": self.replay_ratio,
            "k_max": self.k_max,
            "using_hindsight_target": self.using_hindsight_target,
            "sampling_non_backtracking_steps": self.sampling_non_backtracking_steps,
            "diffusion_cap_slack": self.diffusion_cap_slack,
            "temperature": self.temperature,
            "git_commit": self.git_commit,
            "resolved_seed": self.resolved_seed,
        }
        return {key: value for key, value in fields.items() if value is not None}

    @classmethod
    def from_metadata(
        cls, metadata: Mapping[str, Any] | None
    ) -> "CheckpointTrainingMetadata | None":
        if not metadata:
            return None
        if not any(metadata.get(field_name) is not None for field_name in TRAINING_METADATA_FIELDS):
            return None
        return cls(
            training_stage=_parse_optional_str(metadata, "training_stage"),
            completed_steps=_parse_optional_int(metadata, "completed_steps"),
            completed_grad_updates=_parse_optional_int(metadata, "completed_grad_updates"),
            lr_at_end=_parse_optional_float(metadata, "lr_at_end"),
            dataset_batch_size=_parse_optional_int(metadata, "dataset_batch_size"),
            train_minibatch_size=_parse_optional_int(metadata, "train_minibatch_size"),
            replay_ratio=_parse_optional_int(metadata, "replay_ratio"),
            k_max=_parse_optional_int(metadata, "k_max"),
            using_hindsight_target=_parse_optional_bool(metadata, "using_hindsight_target"),
            sampling_non_backtracking_steps=_parse_optional_int(
                metadata, "sampling_non_backtracking_steps"
            ),
            diffusion_cap_slack=_parse_optional_float(metadata, "diffusion_cap_slack"),
            temperature=_parse_optional_float(metadata, "temperature"),
            git_commit=_parse_optional_str(metadata, "git_commit"),
            resolved_seed=_parse_optional_int(metadata, "resolved_seed"),
        )


def save_params_with_metadata(path: str, params: Any, metadata: Dict[str, Any]):
    """Atomically save model parameters and metadata via same-directory temp file + os.replace."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    parent_dir = parent or "."
    basename = os.path.basename(path) or "checkpoint"

    data = {
        "params": params,
        "metadata": metadata,
        "timestamp": datetime.now().isoformat(),
    }
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=parent_dir,
            prefix=f".{basename}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            pickle.dump(data, tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def load_params_with_metadata(path: str) -> Tuple[Any, Dict[str, Any]]:
    """Load model parameters and metadata from a local checkpoint file."""
    try:
        with open(path, "rb") as f:
            loaded_content = pickle.load(f)
    except (pickle.PickleError, EOFError) as exc:
        raise ValueError(f"Corrupt or unreadable checkpoint '{path}': {exc}") from exc

    # New format: dictionary with 'params' and 'metadata' keys
    if isinstance(loaded_content, dict) and "metadata" in loaded_content:
        return loaded_content.get("params", None), loaded_content.get("metadata", {}) or {}
    # Old format: just the parameters directly as a non-empty Flax param dict
    if isinstance(loaded_content, dict) and loaded_content:
        return loaded_content, {}
    raise ValueError(f"Unrecognized or invalid checkpoint format in '{path}'.")


def merge_params(new_params: Any, old_params: Any) -> Any:
    """
    Merges old_params into new_params.
    Values in old_params take precedence.
    Structure/keys present in new_params but missing in old_params are preserved (new values).
    Useful for initializing new model components (e.g. AQT) while keeping trained weights.
    """
    if old_params is None:
        return new_params

    # Convert to mutable dicts if needed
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

    # If standard dicts, we might need deep copy of target to avoid side effects if mutable,
    # but typically new_params is fresh.
    # We'll use a recursive update function.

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

    # We assume 'target' is a dictionary-like structure representing the full model
    if isinstance(target, dict) and isinstance(source, dict):
        validate_structure(target, source)
        merged = recursive_update(target, source)
    else:
        # Fallback for non-dict (though params should be dicts)
        merged = source

    # Preserve the target container type so from_checkpoint matches model.init's plain dict pytree.
    return freeze(merged) if isinstance(new_params, FrozenDict) else merged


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
            # Only cast floating point types, don't cast integers (e.g. step counters if any)
            if jnp.issubdtype(x.dtype, jnp.floating):
                return x.astype(target_dtype)
        return x

    return jax.tree_util.tree_map(_cast_leaf, params)


_HEAD_PRECISION_SUBTREES = frozenset({"final_dense", "logit_scale"})


def align_inference_params_dtype(params: Any, target_dtype: Any = INFERENCE_PARAM_DTYPE) -> Any:
    """Align 2D+ body weight tensors inside ``params`` to ``target_dtype`` for serving.

    Non-``params`` collections (``batch_stats``, ``aqt``, metadata), 1D parameters
    (Dense/Conv biases, normalization affine parameters, activation parameters,
    ``logit_scale``), and ``HEAD_DTYPE`` subtrees (``final_dense``,
    ``tail_head_resblocks_*``) remain in their stored precision so inference matches
    float32 master weights while halving body matmul/conv weight HBM bandwidth.
    """
    if params is None or target_dtype is None:
        return params

    def _cast_leaf(path: tuple[Any, ...], x: Any) -> Any:
        if not isinstance(x, (jax.Array, np.ndarray)):
            return x
        if x.dtype == target_dtype or not jnp.issubdtype(x.dtype, jnp.floating):
            return x
        if x.ndim < 2:
            return x
        keys = [entry.key for entry in path if isinstance(entry, jax.tree_util.DictKey)]
        if not keys or keys[0] != "params":
            return x
        if any(
            isinstance(key, str)
            and (key in _HEAD_PRECISION_SUBTREES or key.startswith("tail_head_resblocks"))
            for key in keys[1:]
        ):
            return x
        return x.astype(target_dtype)

    return jax.tree_util.tree_map_with_path(_cast_leaf, params)
