"""Lightweight lazy facade for distance-training CLI commands."""

from __future__ import annotations

from typing import TYPE_CHECKING

from _lazy_imports import lazy_dir, load_lazy_export

if TYPE_CHECKING:
    from .app import (
        distance_train,
        distance_train_app,
        heuristic_train_command,
        qfunction_train_command,
    )

__all__ = [
    "distance_train_app",
    "distance_train",
    "heuristic_train_command",
    "qfunction_train_command",
]

_EXPORTS: dict[str, tuple[str, str | None]] = {
    "distance_train_app": ("cli.train_commands.app", "distance_train_app"),
    "distance_train": ("cli.train_commands.app", "distance_train"),
    "heuristic_train_command": ("cli.train_commands.app", "heuristic_train_command"),
    "qfunction_train_command": ("cli.train_commands.app", "qfunction_train_command"),
}


def __getattr__(name: str):
    return load_lazy_export(name, __name__, _EXPORTS, globals())


def __dir__() -> list[str]:
    return lazy_dir(globals(), __all__)
