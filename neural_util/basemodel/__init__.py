from __future__ import annotations

from _lazy_imports import lazy_dir, load_lazy_export

__all__ = ["DistanceModel", "ResMLPModel", "SwiGLUResMLPModel", "TokenGMLPSwiGLUModel"]

_EXPORTS = {
    "DistanceModel": "neural_util.basemodel.base",
    "ResMLPModel": "neural_util.basemodel.resmlp",
    "SwiGLUResMLPModel": "neural_util.basemodel.token_gmlp",
    "TokenGMLPSwiGLUModel": "neural_util.basemodel.token_gmlp",
}


def __getattr__(name: str):
    return load_lazy_export(name, __name__, _EXPORTS, globals())


def __dir__() -> list[str]:
    return lazy_dir(globals(), __all__)
