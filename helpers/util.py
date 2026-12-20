import hashlib
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Type, TypeVar

import numpy as np
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def _git_provenance(repo: Path) -> dict[str, Any]:
    try:
        output = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--show-toplevel", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).splitlines()
        if len(output) != 2 or Path(output[0]).resolve() != repo.resolve():
            return {"revision": "N/A", "dirty": None}
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
        )
        return {"revision": output[1], "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return {"revision": "N/A", "dirty": None}


@lru_cache(maxsize=1)
def runtime_provenance() -> dict[str, Any]:
    """Collect JAX runtime and git revision metadata once per process."""
    import jax
    import puxle
    import xtructure

    repo_roots = {
        "jaxtar": Path(__file__).resolve().parents[1],
        "puxle": Path(puxle.__file__).resolve().parents[1],
        "xtructure": Path(xtructure.__file__).resolve().parents[1],
    }
    return {
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": [f"{device.platform}:{device.device_kind}" for device in jax.devices()],
        "git": {name: _git_provenance(root) for name, root in repo_roots.items()},
    }


def convert_to_serializable_dict(obj: Any) -> Any:
    """Recursively normalize objects for strict RFC-8259 JSON (``allow_nan=False``)."""
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if math.isnan(fval):
            return None
        if math.isinf(fval):
            return "inf" if fval > 0 else "-inf"
        return fval
    if isinstance(obj, BaseModel):
        return convert_to_serializable_dict(obj.model_dump())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): convert_to_serializable_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [convert_to_serializable_dict(i) for i in obj]
    if isinstance(obj, np.ndarray):
        return convert_to_serializable_dict(obj.tolist())
    if isinstance(obj, type):
        return obj.__name__
    if callable(obj):
        return str(obj)
    try:
        json.dumps(obj, allow_nan=False)
        return obj
    except (TypeError, ValueError):
        return str(obj)


def compute_file_sha256(path: str | Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def map_kwargs_to_pydantic(
    model_class: Type[T], kwargs: Dict[str, Any], pop: bool = True
) -> Dict[str, Any]:
    """Extract keys from ``kwargs`` matching ``model_class`` fields."""
    model_fields = model_class.model_fields.keys()
    result = {}
    for k in list(kwargs.keys()):
        if k in model_fields and kwargs[k] is not None:
            if pop:
                result[k] = kwargs.pop(k)
            else:
                result[k] = kwargs[k]
    return result
