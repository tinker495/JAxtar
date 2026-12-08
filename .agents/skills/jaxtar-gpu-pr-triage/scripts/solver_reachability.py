#!/usr/bin/env python3
"""Static AST reachability mapper from modified files to registered JAxtar solvers.

Parses ``config/algorithm_registry.py`` and walks transitive internal imports across
``JAxtar`` (and optional sibling ``Xtructure`` / ``PuXle`` checkouts) without importing
JAX or any project package. Conservative on runtime-injected boundaries (``puxle/*``,
``heuristic/*``, ``qfunction/*``, ``neural_util/*``) so untouched guardrails are pruned
only when a modified file has zero static or runtime-injected path into that solver.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

JAXTAR_INTERNAL_ROOTS = frozenset(
    {
        "JAxtar",
        "cli",
        "config",
        "helpers",
        "heuristic",
        "neural_util",
        "qfunction",
        "train_util",
        "world_model_puzzle",
        "_lazy_imports",
    }
)
SIBLING_INTERNAL_ROOTS = frozenset({"xtructure", "puxle"})
ALL_INTERNAL_ROOTS = JAXTAR_INTERNAL_ROOTS | SIBLING_INTERNAL_ROOTS


@dataclass(frozen=True, slots=True)
class SolverEntry:
    python_id: str
    builder_module: str
    component_kind: str


def _default_jaxtar_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _package_roots(jaxtar_root: Path, workspace_root: Path) -> dict[str, Path]:
    roots: dict[str, Path] = {name: jaxtar_root for name in JAXTAR_INTERNAL_ROOTS}
    xtructure_dir = workspace_root / "Xtructure"
    if (xtructure_dir / "xtructure").is_dir():
        roots["xtructure"] = xtructure_dir
    puxle_dir = workspace_root / "PuXle"
    if (puxle_dir / "puxle").is_dir():
        roots["puxle"] = puxle_dir
    return roots


def _parse_registry(jaxtar_root: Path) -> list[SolverEntry]:
    registry_path = jaxtar_root / "config" / "algorithm_registry.py"
    tree = ast.parse(registry_path.read_text(encoding="utf-8"), filename=str(registry_path))

    imported_symbol_to_module: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                local_name = alias.asname or alias.name
                imported_symbol_to_module[local_name] = node.module

    entries: list[SolverEntry] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Name) and node.func.id == "SearchAlgorithmEntry"):
            continue
        kw: dict[str, ast.expr] = {k.arg: k.value for k in node.keywords if k.arg is not None}
        pid_node = kw.get("python_id")
        fn_node = kw.get("builder_fn")
        kind_node = kw.get("component_kind")
        if not (
            isinstance(pid_node, ast.Constant)
            and isinstance(pid_node.value, str)
            and isinstance(fn_node, ast.Name)
            and isinstance(kind_node, ast.Constant)
            and isinstance(kind_node.value, str)
        ):
            continue
        builder_module = imported_symbol_to_module.get(fn_node.id)
        if builder_module is None:
            raise ValueError(f"Could not resolve builder module for {fn_node.id!r}")
        entries.append(
            SolverEntry(
                python_id=pid_node.value,
                builder_module=builder_module,
                component_kind=kind_node.value,
            )
        )
    if not entries:
        raise ValueError(f"No SearchAlgorithmEntry records found in {registry_path}")
    return entries


def _module_to_path(module_name: str, pkg_roots: dict[str, Path]) -> Path | None:
    parts = module_name.split(".")
    root_dir = pkg_roots.get(parts[0])
    if root_dir is None:
        return None
    candidate_file = root_dir.joinpath(*parts).with_suffix(".py")
    if candidate_file.is_file():
        return candidate_file.resolve()
    candidate_init = root_dir.joinpath(*parts, "__init__.py")
    if candidate_init.is_file():
        return candidate_init.resolve()
    return None


def _parent_inits(module_name: str, pkg_roots: dict[str, Path]) -> list[Path]:
    parts = module_name.split(".")
    root_dir = pkg_roots.get(parts[0])
    if root_dir is None:
        return []
    out: list[Path] = []
    for idx in range(1, len(parts)):
        init_path = root_dir.joinpath(*parts[:idx], "__init__.py")
        if init_path.is_file():
            out.append(init_path.resolve())
    return out


def _file_to_module_parts(path: Path, pkg_roots: dict[str, Path]) -> list[str] | None:
    resolved = path.resolve()
    for root_name, root_dir in pkg_roots.items():
        base = root_dir.resolve()
        try:
            rel = resolved.relative_to(base)
        except ValueError:
            continue
        parts = list(rel.parts)
        if not parts or parts[0].removesuffix(".py") != root_name:
            continue
        if parts[-1] == "__init__.py":
            return parts[:-1]
        parts[-1] = parts[-1].removesuffix(".py")
        return parts
    return None


def _resolve_relative_module(
    current_parts: list[str], is_pkg_init: bool, level: int, module: str | None
) -> str | None:
    if level == 0:
        return module
    anchor = current_parts if is_pkg_init else current_parts[:-1]
    drop = level - 1
    if drop > len(anchor):
        return None
    prefix = anchor[: len(anchor) - drop]
    if module:
        return ".".join(prefix + module.split("."))
    return ".".join(prefix) if prefix else None


def _extract_imports(file_path: Path, pkg_roots: dict[str, Path]) -> set[Path]:
    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    except (OSError, SyntaxError):
        return set()

    current_parts = _file_to_module_parts(file_path, pkg_roots)
    is_pkg_init = file_path.name == "__init__.py"
    targets: set[Path] = set()

    def _add_module(mod_name: str) -> None:
        if not mod_name or mod_name.split(".")[0] not in ALL_INTERNAL_ROOTS:
            return
        for init_file in _parent_inits(mod_name, pkg_roots):
            targets.add(init_file)
        resolved = _module_to_path(mod_name, pkg_roots)
        if resolved is not None:
            targets.add(resolved)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add_module(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 and current_parts is None:
                continue
            base_mod = (
                _resolve_relative_module(current_parts, is_pkg_init, node.level, node.module)
                if node.level > 0 and current_parts is not None
                else node.module
            )
            if base_mod:
                _add_module(base_mod)
                for alias in node.names:
                    if alias.name != "*":
                        _add_module(f"{base_mod}.{alias.name}")
    return targets


def _transitive_closure(
    start_path: Path,
    pkg_roots: dict[str, Path],
    imports_cache: dict[Path, set[Path]],
) -> set[Path]:
    visited: set[Path] = set()
    queue: deque[Path] = deque([start_path.resolve()])
    while queue:
        cur = queue.popleft()
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        targets = imports_cache.get(cur)
        if targets is None:
            targets = _extract_imports(cur, pkg_roots)
            imports_cache[cur] = targets
        for nxt in targets:
            if nxt not in visited:
                queue.append(nxt)
    return visited


def _normalize_modified_file(
    raw: str, jaxtar_root: Path, workspace_root: Path
) -> tuple[Path | None, str]:
    cleaned = raw.strip().replace("\\", "/")
    if ":" in cleaned and not Path(cleaned).is_absolute():
        repo_tag, rel = cleaned.split(":", 1)
        cleaned = f"{repo_tag}/{rel.lstrip('/')}"
    p = Path(cleaned)
    if p.is_absolute() and p.is_file():
        return p.resolve(), cleaned
    for base in (
        workspace_root,
        jaxtar_root,
        workspace_root / "Xtructure",
        workspace_root / "PuXle",
    ):
        cand = (base / cleaned).resolve()
        if cand.is_file():
            return cand, cleaned
    return None, cleaned


def _runtime_injected_scope(norm_rel: str) -> str | None:
    """Return conservative runtime scope for paths injected via solver arguments."""
    lower = norm_rel.lstrip("./")
    if lower.startswith(("PuXle/puxle/", "puxle/")):
        return "all"
    if lower.startswith(("JAxtar/neural_util/", "neural_util/")):
        return "all"
    if lower.startswith(("JAxtar/heuristic/", "heuristic/")):
        return "heuristic"
    if lower.startswith(("JAxtar/qfunction/", "qfunction/")):
        return "qfunction"
    if lower.startswith(("Xtructure/xtructure/", "xtructure/")):
        return "xtructure"
    return None


def analyze_reachability(
    modified_files: list[str], jaxtar_root: Path, workspace_root: Path
) -> dict[str, object]:
    pkg_roots = _package_roots(jaxtar_root, workspace_root)
    solvers = _parse_registry(jaxtar_root)

    closures: dict[str, set[Path]] = {}
    imports_cache: dict[Path, set[Path]] = {}
    for entry in solvers:
        entry_path = _module_to_path(entry.builder_module, pkg_roots)
        if entry_path is None:
            raise FileNotFoundError(
                f"Builder module {entry.builder_module!r} not found under {jaxtar_root}"
            )
        closures[entry.python_id] = _transitive_closure(entry_path, pkg_roots, imports_cache)

    affected_reasons: dict[str, list[str]] = {entry.python_id: [] for entry in solvers}
    unresolved_files: list[str] = []

    for raw in modified_files:
        resolved, norm_rel = _normalize_modified_file(raw, jaxtar_root, workspace_root)
        scope = _runtime_injected_scope(norm_rel)

        if scope == "all":
            for entry in solvers:
                affected_reasons[entry.python_id].append(f"runtime-injected:{norm_rel}")
            continue
        if scope in ("heuristic", "qfunction"):
            for entry in solvers:
                if entry.component_kind == scope:
                    affected_reasons[entry.python_id].append(f"runtime-{scope}:{norm_rel}")
            continue
        if resolved is None:
            unresolved_files.append(norm_rel)
            for entry in solvers:
                affected_reasons[entry.python_id].append(f"unresolved-conservative:{norm_rel}")
            continue

        matched_any = False
        for entry in solvers:
            if resolved in closures[entry.python_id]:
                affected_reasons[entry.python_id].append(f"static-import:{norm_rel}")
                matched_any = True
        if not matched_any and scope == "xtructure":
            for entry in solvers:
                affected_reasons[entry.python_id].append(f"xtructure-conservative:{norm_rel}")

    affected = [entry.python_id for entry in solvers if affected_reasons[entry.python_id]]
    unaffected = [entry.python_id for entry in solvers if not affected_reasons[entry.python_id]]
    return {
        "modified_files": modified_files,
        "unresolved_files": unresolved_files,
        "affected_solvers": affected,
        "unaffected_solvers": unaffected,
        "reasons": {k: v for k, v in affected_reasons.items() if v},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Map modified files to affected/unaffected JAxtar registered solvers via AST."
    )
    parser.add_argument(
        "--modified-files",
        nargs="+",
        required=True,
        help="Modified file paths (workspace-relative, repo-relative, or repo:relpath).",
    )
    parser.add_argument(
        "--jaxtar-root",
        type=Path,
        default=_default_jaxtar_root(),
        help="Path to the JAxtar repository root (defaults to enclosing checkout).",
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=None,
        help="Optional umbrella workspace root containing sibling Xtructure/ and PuXle/.",
    )
    args = parser.parse_args(argv)
    jaxtar_root = args.jaxtar_root.resolve()
    workspace_root = (
        args.workspace_root.resolve() if args.workspace_root is not None else jaxtar_root.parent
    )
    result = analyze_reachability(args.modified_files, jaxtar_root, workspace_root)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
