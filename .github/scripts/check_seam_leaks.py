#!/usr/bin/env python3
"""AST-based seam-leakage guard for standalone JAxtar CI."""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SOURCE_ROOTS = (
    "JAxtar",
    "cli",
    "config",
    "helpers",
    "heuristic",
    "qfunction",
    "train_util",
    "neural_util",
)

UPSTREAM_PACKAGES = {
    "xtructure": "Xtructure",
    "puxle": "PuXle",
}

SANCTIONED_SEAMS: dict[str, frozenset[str]] = {
    "xtructure": frozenset(
        {
            "xtructure",
            "xtructure.numpy",
            "xtructure.xtructure_numpy",
            "xtructure.io",
            "xtructure.core.layout",
            "xtructure.core.display",
            "xtructure.core.packing",
        }
    ),
    "puxle": frozenset(
        {
            "puxle",
            "puxle.benchmark",
            "puxle.core.trajectory",
        }
    ),
}

UNAPPROVED_PACKAGE_CHILDREN: dict[str, frozenset[str]] = {
    "xtructure": frozenset({"core", "hashtable", "bgpq", "queue", "stack", "block_pool", "ragged"}),
    "puxle": frozenset({"core", "puzzles", "render", "utils", "cli", "world_model"}),
}

JAXTAR_FORBIDDEN_CORE_IMPORTERS: frozenset[str] = frozenset(
    {"heuristic", "qfunction", "neural_util", "train_util"}
)

JAXTAR_CONFIG_CORE_IMPORTER_FILES: frozenset[str] = frozenset({"config/algorithm_registry.py"})

JAXTAR_CORE_ALLOWED_INTRA_TARGETS: frozenset[str] = frozenset(
    {
        "heuristic.heuristic_base",
        "qfunction.q_base",
    }
)

JAXTAR_FORBIDDEN_INTRA_IMPORTS: dict[str, frozenset[str]] = {
    "train_util": frozenset({"neural_util"}),
}

_AGNOSTIC_INFRA_PUXLE_EXPORTS: dict[str, frozenset[str]] = {
    "puxle": frozenset({"Puzzle", "PuzzleMetadata"}),
    "puxle.benchmark": frozenset({"Benchmark", "BenchmarkSample"}),
}

JAXTAR_PUZZLE_AGNOSTIC_PUXLE_EXPORTS: dict[str, dict[str, frozenset[str]]] = {
    "JAxtar": {
        "puxle": frozenset({"Puzzle"}),
    },
    "qfunction": _AGNOSTIC_INFRA_PUXLE_EXPORTS,
    "train_util": _AGNOSTIC_INFRA_PUXLE_EXPORTS,
    "helpers": _AGNOSTIC_INFRA_PUXLE_EXPORTS,
    "cli": _AGNOSTIC_INFRA_PUXLE_EXPORTS,
}

JAXTAR_PUZZLE_AGNOSTIC_PUXLE_WHOLE_MODULES: dict[str, frozenset[str]] = {
    "JAxtar": frozenset(),
    "qfunction": frozenset({"puxle.core.trajectory"}),
    "train_util": frozenset({"puxle.core.trajectory"}),
    "helpers": frozenset({"puxle.core.trajectory"}),
    "cli": frozenset({"puxle.core.trajectory"}),
}

# `helpers/util.py::runtime_provenance` bare-imports `puxle` solely to read `puxle.__file__`.
JAXTAR_BARE_PUXLE_IMPORT_PACKAGES: frozenset[str] = frozenset({"helpers"})

XTRUCTURE_INTERNAL_STORAGE_ATTRS: frozenset[str] = frozenset(
    {
        "key_buffer",
        "val_buffer",
        "key_store",
        "val_store",
        "bucket_fill_levels",
        "fingerprints",
        "key_spec",
        "free_ids",
        "allocated_mask",
    }
)

EXCLUDED_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    ".git",
    "build",
    "dist",
    "runs",
    "docs",
    "tests",
    "scripts",
}


@dataclass(frozen=True)
class SeamViolation:
    path: str
    lineno: int
    kind: str
    raw_import: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "lineno": self.lineno,
            "kind": self.kind,
            "raw_import": self.raw_import,
            "reason": self.reason,
        }


def iter_source_files(root: Path) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for top_pkg in SOURCE_ROOTS:
        base = root / top_pkg
        candidates: Iterable[Path] = base.rglob("*.py") if base.is_dir() else ()
        for path in candidates:
            rel = path.relative_to(root)
            if any(part in EXCLUDED_PARTS or part.endswith(".egg-info") for part in rel.parts):
                continue
            if path.name.startswith("test_") or path.name.endswith("_test.py"):
                continue
            if path not in seen:
                files.append((top_pkg, path))
                seen.add(path)
    return sorted(files, key=lambda item: item[1].relative_to(root).as_posix())


def _is_private_name(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _has_private_segment(dotted_name: str) -> bool:
    return any(_is_private_name(part) for part in dotted_name.split(".") if part)


def _display_path(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _jaxtar_package_relpath(root: Path, path: Path, source_top: str) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        pass
    parts = resolved.parts
    for idx, part in enumerate(parts):
        if part == source_top:
            return "/".join(parts[idx:])
    return path.name


def _infer_source_top(root: Path, path: Path) -> str:
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(root.resolve())
        if rel.parts and rel.parts[0] in SOURCE_ROOTS:
            return rel.parts[0]
    except ValueError:
        for part in reversed(resolved.parts[:-1]):
            if part in SOURCE_ROOTS:
                return part
    return "JAxtar"


def _check_jaxtar_intra_import(
    source_top: str,
    pkg_relpath: str,
    top: str,
    target_name: str,
    asname: str | None,
    lineno: int,
    rel_path: str,
    raw: str,
) -> SeamViolation | None:
    if top in JAXTAR_FORBIDDEN_INTRA_IMPORTS.get(source_top, ()):
        return SeamViolation(
            path=rel_path,
            lineno=lineno,
            kind="reverse-package-dependency",
            raw_import=raw,
            reason=(
                f"`{source_top}` must not import `{top}` (`{target_name}`); "
                "preserve unidirectional layer dependencies."
            ),
        )
    if top == "JAxtar":
        if source_top in JAXTAR_FORBIDDEN_CORE_IMPORTERS:
            return SeamViolation(
                path=rel_path,
                lineno=lineno,
                kind="reverse-package-dependency",
                raw_import=raw,
                reason=(
                    f"`{source_top}` must not import Search Core `JAxtar` (`{target_name}`); "
                    "keep puzzle-specific or evaluator helpers outside `JAxtar/`."
                ),
            )
        if source_top == "config" and pkg_relpath not in JAXTAR_CONFIG_CORE_IMPORTER_FILES:
            return SeamViolation(
                path=rel_path,
                lineno=lineno,
                kind="reverse-package-dependency",
                raw_import=raw,
                reason=(
                    f"`{pkg_relpath}` must not import Search Core `JAxtar` (`{target_name}`); "
                    f"only {', '.join(sorted(JAXTAR_CONFIG_CORE_IMPORTER_FILES))} may wire Search Core."
                ),
            )
    if source_top == "JAxtar":
        if target_name not in JAXTAR_CORE_ALLOWED_INTRA_TARGETS:
            return SeamViolation(
                path=rel_path,
                lineno=lineno,
                kind="disallowed-core-dependency",
                raw_import=raw,
                reason=(
                    f"Search Core `JAxtar` cannot import `{target_name}`; allowed intra-repo targets are "
                    f"{', '.join(sorted(JAXTAR_CORE_ALLOWED_INTRA_TARGETS))}."
                ),
            )
        # Unaliased dotted imports bind the parent package (`heuristic`, `qfunction`, `helpers`),
        # exposing sibling concrete modules via lazy package exports.
        if asname is None and "." in target_name:
            return SeamViolation(
                path=rel_path,
                lineno=lineno,
                kind="disallowed-core-dependency",
                raw_import=raw,
                reason=(
                    f"Search Core `JAxtar` must use `from {target_name} import ...` or an explicit alias "
                    f"instead of bare `import {target_name}` (which binds `{top}`)."
                ),
            )
    return None


def _check_jaxtar_intra_import_from(
    source_top: str,
    pkg_relpath: str,
    top: str,
    mod: str,
    aliases: list[ast.alias],
    lineno: int,
    rel_path: str,
    raw: str,
) -> list[SeamViolation]:
    if top in JAXTAR_FORBIDDEN_INTRA_IMPORTS.get(source_top, ()):
        violation = _check_jaxtar_intra_import(
            source_top, pkg_relpath, top, mod, None, lineno, rel_path, raw
        )
        return [] if violation is None else [violation]
    if top == "JAxtar":
        violation = _check_jaxtar_intra_import(
            source_top, pkg_relpath, top, mod, None, lineno, rel_path, raw
        )
        return [] if violation is None else [violation]
    if source_top != "JAxtar" or mod in JAXTAR_CORE_ALLOWED_INTRA_TARGETS:
        return []
    invalid_targets: list[str] = []
    for alias in aliases:
        if alias.name == "*":
            if mod not in invalid_targets:
                invalid_targets.append(mod)
            continue
        candidate = f"{mod}.{alias.name}"
        if candidate not in JAXTAR_CORE_ALLOWED_INTRA_TARGETS and candidate not in invalid_targets:
            invalid_targets.append(candidate)
    return [
        SeamViolation(
            path=rel_path,
            lineno=lineno,
            kind="disallowed-core-dependency",
            raw_import=raw,
            reason=(
                f"Search Core `JAxtar` cannot import `{target}`; allowed intra-repo targets are "
                f"{', '.join(sorted(JAXTAR_CORE_ALLOWED_INTRA_TARGETS))}."
            ),
        )
        for target in invalid_targets
    ]


def _check_jaxtar_agnostic_puxle_import(
    source_top: str,
    alias: ast.alias,
    lineno: int,
    rel_path: str,
    raw: str,
    bare_puxle_aliases: set[str],
) -> SeamViolation | None:
    if source_top not in JAXTAR_PUZZLE_AGNOSTIC_PUXLE_EXPORTS:
        return None
    if alias.name in JAXTAR_PUZZLE_AGNOSTIC_PUXLE_WHOLE_MODULES[source_top]:
        if alias.asname is None:
            # Unaliased `import puxle.core.trajectory` binds `puxle`; track it so
            # `puxle.<ConcretePuzzle>` accesses are still rejected.
            bare_puxle_aliases.add("puxle")
        return None
    if alias.name == "puxle" and source_top in JAXTAR_BARE_PUXLE_IMPORT_PACKAGES:
        bare_puxle_aliases.add(alias.asname or "puxle")
        return None
    return SeamViolation(
        path=rel_path,
        lineno=lineno,
        kind="concrete-puzzle-in-agnostic-package",
        raw_import=raw,
        reason=(
            f"Puzzle-agnostic package `{source_top}` cannot bare-import `{alias.name}`; "
            "import only abstract contracts explicitly."
        ),
    )


def _check_jaxtar_agnostic_puxle_import_from(
    source_top: str,
    mod: str,
    aliases: list[ast.alias],
    lineno: int,
    rel_path: str,
    raw: str,
) -> list[SeamViolation]:
    if source_top not in JAXTAR_PUZZLE_AGNOSTIC_PUXLE_EXPORTS:
        return []
    whole_modules = JAXTAR_PUZZLE_AGNOSTIC_PUXLE_WHOLE_MODULES[source_top]
    if mod in whole_modules:
        return []
    allowed_by_mod = JAXTAR_PUZZLE_AGNOSTIC_PUXLE_EXPORTS[source_top]
    violations: list[SeamViolation] = []
    if mod not in allowed_by_mod:
        for alias in aliases:
            if alias.name != "*" and f"{mod}.{alias.name}" in whole_modules:
                continue
            violations.append(
                SeamViolation(
                    path=rel_path,
                    lineno=lineno,
                    kind="concrete-puzzle-in-agnostic-package",
                    raw_import=raw,
                    reason=(
                        f"Puzzle-agnostic package `{source_top}` cannot import `{mod}.{alias.name}`; "
                        "keep concrete puzzle dependencies in `config`, `heuristic`, or `neural_util`."
                    ),
                )
            )
        return violations
    allowed_names = allowed_by_mod[mod]
    for alias in aliases:
        if alias.name == "*" or alias.name not in allowed_names:
            violations.append(
                SeamViolation(
                    path=rel_path,
                    lineno=lineno,
                    kind="concrete-puzzle-in-agnostic-package",
                    raw_import=raw,
                    reason=(
                        f"Puzzle-agnostic package `{source_top}` cannot import `{mod}.{alias.name}`; "
                        f"allowed exports from `{mod}` are {', '.join(sorted(allowed_names))}."
                    ),
                )
            )
    return violations


def _check_bare_puxle_attribute_access(
    tree: ast.AST,
    source_top: str,
    rel_path: str,
    bare_puxle_aliases: set[str],
) -> list[SeamViolation]:
    if not bare_puxle_aliases:
        return []
    allowed_exports = JAXTAR_PUZZLE_AGNOSTIC_PUXLE_EXPORTS[source_top]["puxle"]
    whole_modules = JAXTAR_PUZZLE_AGNOSTIC_PUXLE_WHOLE_MODULES[source_top]
    parent_by_id: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_by_id[id(child)] = parent

    violations: list[SeamViolation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        # Only inspect the outermost Attribute of a dotted chain (`puxle.core.trajectory.X`).
        if id(node) in parent_by_id:
            parent = parent_by_id[id(node)]
            if isinstance(parent, ast.Attribute) and parent.value is node:
                continue
        attrs: list[str] = []
        cur: ast.AST = node
        while isinstance(cur, ast.Attribute):
            attrs.append(cur.attr)
            cur = cur.value
        if not isinstance(cur, ast.Name) or cur.id not in bare_puxle_aliases:
            continue
        attrs.reverse()
        first_attr = attrs[0]
        if (first_attr.startswith("__") and first_attr.endswith("__")) or (
            first_attr in allowed_exports
        ):
            continue
        dotted_canonical = ".".join(("puxle", *attrs))
        if any(
            dotted_canonical == whole or dotted_canonical.startswith(f"{whole}.")
            for whole in whole_modules
        ):
            continue
        violations.append(
            SeamViolation(
                path=rel_path,
                lineno=node.lineno,
                kind="concrete-puzzle-in-agnostic-package",
                raw_import=".".join((cur.id, *attrs)),
                reason=(
                    f"Puzzle-agnostic package `{source_top}` cannot access `{dotted_canonical}`; "
                    f"allowed attributes are dunder metadata or {', '.join(sorted(allowed_exports))}."
                ),
            )
        )
    return violations


def _hash_table_receivers(tree: ast.AST) -> set[ast.expr]:
    """Track common HashTable bindings in each scope without reserving the name 'table'."""
    receivers: set[ast.expr] = set()
    table_names = {"hashtable", "hash_table"}

    def binding(expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            return f"{expr.value.id}.{expr.attr}"
        return None

    def is_type(expr: ast.expr | None, types: set[str]) -> bool:
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return is_type(expr.left, types) or is_type(expr.right, types)
        if (
            isinstance(expr, ast.Subscript)
            and isinstance(expr.value, ast.Name)
            and expr.value.id == "Optional"
        ):
            return is_type(expr.slice, types)
        if isinstance(expr, ast.Name):
            return expr.id in types
        if isinstance(expr, ast.Constant):
            return isinstance(expr.value, str) and expr.value in types
        return isinstance(expr, ast.Attribute) and expr.attr == "HashTable"

    def is_insert(expr: ast.expr | None) -> bool:
        return (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr in {"insert", "parallel_insert", "parallel_insert_resolved"}
            and expr.func.value in receivers
        )

    def visit(node: ast.AST, names: set[str], types: set[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            names, types = names.copy(), types.copy()
        if isinstance(node, ast.ImportFrom) and node.module == "xtructure":
            types.update(a.asname for a in node.names if a.name == "HashTable" and a.asname)
        if isinstance(node, ast.arg):
            names.discard(node.arg)
            if is_type(node.annotation, types):
                names.add(node.arg)
        for child in ast.iter_child_nodes(node):
            visit(child, names, types)

        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in table_names or binding(node) in names:
                receivers.add(node)
        elif isinstance(node, ast.Call):
            fn = node.func
            if is_type(fn, types) or (
                isinstance(fn, ast.Attribute)
                and (
                    (fn.attr == "build" and is_type(fn.value, types))
                    or (fn.attr == "replace" and fn.value in receivers)
                )
            ):
                receivers.add(node)
        elif isinstance(node, ast.Subscript) and is_insert(node.value):
            if isinstance(node.slice, ast.Constant) and node.slice.value == 0:
                receivers.add(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            typed = isinstance(node, ast.AnnAssign) and is_type(node.annotation, types)
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                bound = typed or (node.value is not None and node.value in receivers)
                if isinstance(target, (ast.Tuple, ast.List)) and target.elts:
                    # All insert APIs return the updated table as the first element.
                    target = target.elts[0]
                    bound = is_insert(node.value)
                if (name := binding(target)) is not None:
                    names.discard(name)
                    if bound:
                        names.add(name)

    visit(tree, set(), {"HashTable"})
    return receivers


def _check_xtructure_internal_storage_access(
    tree: ast.AST,
    source: str,
    rel_path: str,
) -> list[SeamViolation]:
    violations: list[SeamViolation] = []
    receivers = _hash_table_receivers(tree)

    def is_storage(receiver: ast.expr, attr: str | None) -> bool:
        return attr in XTRUCTURE_INTERNAL_STORAGE_ATTRS or (
            attr == "table" and receiver in receivers
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and is_storage(node.value, node.attr):
            raw = (ast.get_source_segment(source, node) or f".{node.attr}").strip()
            violations.append(
                SeamViolation(
                    path=rel_path,
                    lineno=node.lineno,
                    kind="xtructure-internal-storage-access",
                    raw_import=raw,
                    reason=(
                        f"Direct access to Xtructure internal storage attribute `{node.attr}`; "
                        "use the container's public API instead."
                    ),
                )
            )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "replace"
        ):
            for kw in node.keywords:
                if is_storage(node.func.value, kw.arg):
                    raw = (ast.get_source_segment(source, kw) or f"{kw.arg}=...").strip()
                    violations.append(
                        SeamViolation(
                            path=rel_path,
                            lineno=kw.lineno,
                            kind="xtructure-internal-storage-access",
                            raw_import=raw,
                            reason=(
                                f"Direct `.replace({kw.arg}=...)` mutation of Xtructure internal "
                                "storage; use the container's public API instead."
                            ),
                        )
                    )
    violations.sort(key=lambda v: (v.lineno, v.raw_import))
    return violations


def check_file_for_leaks(root: Path, path: Path, source_top: str) -> list[SeamViolation]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    rel_path = _display_path(root, path)
    pkg_relpath = _jaxtar_package_relpath(root, path, source_top)
    violations: list[SeamViolation] = []
    intra_pkgs = frozenset(SOURCE_ROOTS)
    bare_puxle_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            raw = (ast.get_source_segment(source, node) or "").strip()
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in UPSTREAM_PACKAGES:
                    target_repo = UPSTREAM_PACKAGES[top]
                    if _has_private_segment(alias.name):
                        violations.append(
                            SeamViolation(
                                path=rel_path,
                                lineno=node.lineno,
                                kind="private-cross-repo-import",
                                raw_import=raw,
                                reason=(
                                    f"Private cross-repo import `{alias.name}`; "
                                    f"expose or deepen a public seam in `{target_repo}`."
                                ),
                            )
                        )
                    elif alias.name not in SANCTIONED_SEAMS[top]:
                        violations.append(
                            SeamViolation(
                                path=rel_path,
                                lineno=node.lineno,
                                kind="internal-cross-repo-seam",
                                raw_import=raw,
                                reason=(
                                    f"Internal cross-repo import `{alias.name}` from "
                                    f"`{target_repo}`; use a sanctioned seam."
                                ),
                            )
                        )
                    elif top == "puxle":
                        agnostic_violation = _check_jaxtar_agnostic_puxle_import(
                            source_top, alias, node.lineno, rel_path, raw, bare_puxle_aliases
                        )
                        if agnostic_violation is not None:
                            violations.append(agnostic_violation)
                elif top in intra_pkgs and top != source_top:
                    if _has_private_segment(alias.name):
                        violations.append(
                            SeamViolation(
                                path=rel_path,
                                lineno=node.lineno,
                                kind="private-cross-package-import",
                                raw_import=raw,
                                reason=(
                                    f"Private cross-package import `{alias.name}` from `{top}`; "
                                    "promote the helper or keep it behind a public seam."
                                ),
                            )
                        )
                    else:
                        layer_violation = _check_jaxtar_intra_import(
                            source_top,
                            pkg_relpath,
                            top,
                            alias.name,
                            alias.asname,
                            node.lineno,
                            rel_path,
                            raw,
                        )
                        if layer_violation is not None:
                            violations.append(layer_violation)
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            mod = node.module
            top = mod.split(".")[0]
            raw = (ast.get_source_segment(source, node) or "").strip()
            has_private_alias = any(
                _is_private_name(alias.name) for alias in node.names if alias.name != "*"
            )

            if top in UPSTREAM_PACKAGES:
                target_repo = UPSTREAM_PACKAGES[top]
                if _has_private_segment(mod) or has_private_alias:
                    violations.append(
                        SeamViolation(
                            path=rel_path,
                            lineno=node.lineno,
                            kind="private-cross-repo-import",
                            raw_import=raw,
                            reason=(
                                f"Private symbol or module imported from `{target_repo}`; "
                                f"fix the invariant or deepen the seam in `{target_repo}`."
                            ),
                        )
                    )
                    continue
                invalid_seams: list[str] = []
                for alias in node.names:
                    if alias.name == "*":
                        if mod not in SANCTIONED_SEAMS[top] and mod not in invalid_seams:
                            invalid_seams.append(mod)
                        continue
                    candidate = f"{mod}.{alias.name}"
                    if mod == top and alias.name in UNAPPROVED_PACKAGE_CHILDREN[top]:
                        if candidate not in invalid_seams:
                            invalid_seams.append(candidate)
                        continue
                    if candidate in SANCTIONED_SEAMS[top]:
                        continue
                    if mod not in SANCTIONED_SEAMS[top] and mod not in invalid_seams:
                        invalid_seams.append(mod)
                if invalid_seams:
                    for invalid_seam in invalid_seams:
                        violations.append(
                            SeamViolation(
                                path=rel_path,
                                lineno=node.lineno,
                                kind="internal-cross-repo-seam",
                                raw_import=raw,
                                reason=(
                                    f"Unsanctioned internal seam `{invalid_seam}` imported from "
                                    f"`{target_repo}`; use a sanctioned seam or update CONTEXT.md."
                                ),
                            )
                        )
                elif top == "puxle":
                    violations.extend(
                        _check_jaxtar_agnostic_puxle_import_from(
                            source_top, mod, node.names, node.lineno, rel_path, raw
                        )
                    )
            elif top in intra_pkgs and top != source_top:
                if _has_private_segment(mod) or has_private_alias:
                    violations.append(
                        SeamViolation(
                            path=rel_path,
                            lineno=node.lineno,
                            kind="private-cross-package-import",
                            raw_import=raw,
                            reason=(
                                f"Private symbol or module imported across packages from `{top}`; "
                                "promote the helper to a public seam."
                            ),
                        )
                    )
                else:
                    violations.extend(
                        _check_jaxtar_intra_import_from(
                            source_top,
                            pkg_relpath,
                            top,
                            mod,
                            node.names,
                            node.lineno,
                            rel_path,
                            raw,
                        )
                    )
    violations.extend(
        _check_bare_puxle_attribute_access(tree, source_top, rel_path, bare_puxle_aliases)
    )
    violations.extend(_check_xtructure_internal_storage_access(tree, source, rel_path))
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Repository root (default: current directory)")
    parser.add_argument(
        "--check-file",
        type=Path,
        default=None,
        help="Check a single file path as part of `JAxtar`",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    violations: list[SeamViolation] = []
    if args.check_file is not None:
        files_checked = 1
        target = args.check_file.resolve()
        violations.extend(check_file_for_leaks(root, target, _infer_source_top(root, target)))
    else:
        files = iter_source_files(root)
        files_checked = len(files)
        for source_top, path in files:
            violations.extend(check_file_for_leaks(root, path, source_top))

    if args.json:
        print(
            json.dumps(
                {
                    "failed": bool(violations),
                    "files_checked": files_checked,
                    "violation_count": len(violations),
                    "violations": [v.to_dict() for v in violations],
                },
                indent=2,
            )
        )
    else:
        print(f"Files checked: {files_checked}, Seam violations: {len(violations)}")
        for v in violations:
            print(f"  {v.path}:{v.lineno} [{v.kind}] {v.raw_import}\n    -> {v.reason}")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
