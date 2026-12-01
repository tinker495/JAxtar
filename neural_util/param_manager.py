import os
import pickle
from datetime import datetime
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
from flax.core.frozen_dict import FrozenDict, freeze, unfreeze
from flax.traverse_util import flatten_dict, unflatten_dict

from neural_util.dtypes import PARAM_DTYPE


def save_params_with_metadata(path: str, params: Any, metadata: Dict[str, Any]):
    """
    Saves model parameters along with metadata to a specified path.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    data = {
        "params": params,
        "metadata": metadata,
        "timestamp": datetime.now().isoformat(),  # Add a timestamp automatically
    }
    with open(path, "wb") as f:
        pickle.dump(data, f)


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
            # Only cast floating point types, don't cast integers (e.g. step counters if any)
            if jnp.issubdtype(x.dtype, jnp.floating):
                return x.astype(target_dtype)
        return x

    return jax.tree_util.tree_map(_cast_leaf, params)
