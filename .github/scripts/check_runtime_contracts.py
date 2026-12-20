#!/usr/bin/env python3
"""Verify standalone dependency, import-symbol, lazy-export, and CLI contracts."""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

SOURCE_ROOTS: tuple[str, ...] = (
    "JAxtar",
    "cli",
    "config",
    "helpers",
    "heuristic",
    "qfunction",
    "train_util",
    "neural_util",
)
EXPECTED_GIT_DEPS: dict[str, str] = {
    "puxle": "git+https://github.com/tinker495/PuXle.git@main",
    "xtructure": "git+https://github.com/tinker495/xtructure.git@main",
}
VERSION_ASSIGNMENT_FILES: tuple[tuple[str, str], ...] = ()
EXTRA_CLI_HELP_INVOCATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("JAxtar.entrypoints:cli", ("test", "--help")),
    ("JAxtar.entrypoints:cli", ("benchmark", "--help")),
    ("JAxtar.entrypoints:cli", ("distance-train", "--help")),
)
EXCLUDED_PARTS: frozenset[str] = frozenset(
    {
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
    }
)


def _normalize_dep(dep: str) -> str:
    return "".join(dep.split()).replace('"', "'")


def check_pyproject_contracts(root: Path) -> list[str]:
    errors: list[str] = []
    manifest = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = manifest.get("project", {})
    deps: list[str] = list(project.get("dependencies", ()))
    normalized = [_normalize_dep(dep) for dep in deps]

    if not any(dep.startswith("jax[cuda]>=0.11.2;sys_platform=='linux'") for dep in normalized):
        errors.append(
            "pyproject.toml must declare `jax[cuda]>=0.11.2; sys_platform == 'linux'` "
            "in [project].dependencies so default Linux installs include CUDA."
        )

    optional = project.get("optional-dependencies", {})
    for forbidden_extra in ("cuda", "gpu", "benchmark", "logging", "train"):
        if forbidden_extra in optional:
            errors.append(
                f"pyproject.toml must not define optional extra `{forbidden_extra}`; "
                "fold runtime dependencies into [project].dependencies."
            )

    uv_sources = manifest.get("tool", {}).get("uv", {}).get("sources", {})
    for pkg in EXPECTED_GIT_DEPS:
        if pkg in uv_sources:
            errors.append(
                f"pyproject.toml [tool.uv.sources] must not override `{pkg}` in standalone repos."
            )

    for pkg, expected_url in EXPECTED_GIT_DEPS.items():
        matching = [dep for dep in deps if dep.split("@", 1)[0].strip().lower() == pkg.lower()]
        if len(matching) != 1:
            errors.append(
                f"pyproject.toml must declare `{pkg} @ {expected_url}` in [project].dependencies."
            )
            continue
        _, _, raw_target = matching[0].partition("@")
        target = raw_target.strip()
        if target.lower() != expected_url.lower():
            errors.append(
                f"pyproject.toml dependency `{matching[0]}` must track `@main` "
                f"(`{pkg} @ {expected_url}`)."
            )

    # JAxtar officially uses a checkout/editable-only packaging layout: only `JAxtar*`
    # is packaged by setuptools while `JAxtar/entrypoints.py` guards checkout-local CLI use.
    find_cfg = manifest.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find", {})
    if find_cfg.get("include") != ["JAxtar*"]:
        errors.append(
            "pyproject.toml [tool.setuptools.packages.find].include must remain `['JAxtar*']` "
            "under JAxtar's checkout-only contract (see JAxtar/entrypoints.py)."
        )
    if not (root / "JAxtar" / "entrypoints.py").is_file():
        errors.append("JAxtar/entrypoints.py is missing (required for checkout-only CLI contract).")

    return errors


def _extract_top_level_str_assign(path: Path, name: str) -> str | None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == name
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    return node.value.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return node.value.value
    return None


def check_version_consistency(root: Path) -> list[str]:
    errors: list[str] = []
    manifest = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    expected = manifest.get("project", {}).get("version")
    if not isinstance(expected, str) or not expected.strip():
        return ["pyproject.toml is missing a string `[project].version`."]

    citation_path = root / "CITATION.cff"
    if not citation_path.is_file():
        errors.append("CITATION.cff is missing.")
    else:
        citation_version: str | None = None
        for line in citation_path.read_text(encoding="utf-8").splitlines():
            match = re.match(r'^version\s*:\s*["\']?([^"\'#\s]+)["\']?', line)
            if match:
                citation_version = match.group(1)
                break
        if citation_version != expected:
            errors.append(
                f"CITATION.cff version `{citation_version}` does not match "
                f"pyproject.toml version `{expected}`."
            )

    for rel_path, attr_name in VERSION_ASSIGNMENT_FILES:
        file_path = root / rel_path
        if not file_path.is_file():
            errors.append(f"Expected version file `{rel_path}` is missing.")
            continue
        found = _extract_top_level_str_assign(file_path, attr_name)
        if found != expected:
            errors.append(
                f"`{rel_path}` `{attr_name}` (`{found}`) does not match "
                f"pyproject.toml version `{expected}`."
            )

    return errors


def _read_locked_git_deps(root: Path) -> tuple[list[str], dict[str, tuple[str, str]]]:
    errors: list[str] = []
    locked: dict[str, tuple[str, str]] = {}
    lock_path = root / "uv.lock"
    if not lock_path.is_file():
        return ["uv.lock is missing."], locked

    lock_data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    packages = {
        pkg["name"].lower(): pkg
        for pkg in lock_data.get("package", ())
        if isinstance(pkg, dict) and "name" in pkg
    }

    for pkg_name in EXPECTED_GIT_DEPS:
        pkg = packages.get(pkg_name.lower())
        if pkg is None:
            errors.append(f"uv.lock is missing package `{pkg_name}`.")
            continue
        git_src = pkg.get("source", {}).get("git")
        if not isinstance(git_src, str) or "#" not in git_src:
            errors.append(
                f"uv.lock package `{pkg_name}` must resolve from Git (`source.git`), got {git_src!r}."
            )
            continue
        if "?rev=main#" not in git_src:
            errors.append(
                f"uv.lock package `{pkg_name}` must resolve `?rev=main#...`, got `{git_src}`."
            )
            continue
        repo_part, locked_sha = git_src.split("#", 1)
        repo_url = repo_part.split("?", 1)[0]
        locked[pkg_name.lower()] = (repo_url, locked_sha)

    return errors, locked


def check_lockfile_main_commits(root: Path, *, check_upstream_main: bool = False) -> list[str]:
    errors, locked = _read_locked_git_deps(root)
    if not check_upstream_main:
        return errors

    for pkg_name in EXPECTED_GIT_DEPS:
        dep_entry = locked.get(pkg_name.lower())
        if dep_entry is None:
            continue
        repo_url, locked_sha = dep_entry
        proc = subprocess.run(
            ["git", "ls-remote", repo_url, "refs/heads/main"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            errors.append(f"Failed to query `{repo_url}` refs/heads/main: {proc.stderr.strip()}")
            continue
        remote_sha = proc.stdout.split()[0].strip()
        if locked_sha != remote_sha:
            errors.append(
                f"uv.lock pins `{pkg_name}` to {locked_sha[:12]}, "
                f"but `{repo_url}` main is {remote_sha[:12]}. "
                f"Refresh with: uv lock --upgrade-package {pkg_name}"
            )

    return errors


def _find_git_repo_root(path: Path) -> Path | None:
    for candidate in (path, *path.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def check_editable_git_dep_alignment(root: Path, *, check_checkout: bool = True) -> list[str]:
    """Warn when editable git dependencies in the active environment differ from uv.lock."""
    warnings: list[str] = []
    _, locked = _read_locked_git_deps(root)

    for pkg_name, (_repo_url, locked_sha) in locked.items():
        spec = importlib.util.find_spec(pkg_name)
        if spec is None or spec.origin is None:
            continue
        origin_path = Path(spec.origin).resolve()
        if "site-packages" in origin_path.parts or "dist-packages" in origin_path.parts:
            continue
        repo_dir = _find_git_repo_root(origin_path.parent)
        if repo_dir is None:
            continue
        try:
            head_sha, branch = subprocess.check_output(
                ["git", "rev-parse", "HEAD", "--abbrev-ref", "HEAD"],
                cwd=repo_dir,
                text=True,
                timeout=10,
            ).splitlines()
        except (OSError, subprocess.SubprocessError) as exc:
            warnings.append(f"Cannot compare editable {pkg_name} to uv.lock: {exc}")
            continue
        if check_checkout:
            warnings.extend(check_checkout_alignment(repo_dir, branch=branch))
        if head_sha != locked_sha:
            warnings.append(
                f"Editable `{pkg_name}` ({branch} @ {head_sha[:12]}) differs from "
                f"uv.lock ({locked_sha[:12]}); local runs may diverge from standalone CI."
            )

    return warnings


def _extract_string_list(node: ast.AST) -> list[str] | None:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    items: list[str] = []
    for elt in node.elts:
        if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
            return None
        items.append(elt.value)
    return items


def _is_type_checking_guard(test: ast.AST) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name):
        return test.value.id == "typing" and test.attr == "TYPE_CHECKING"
    return False


def _type_checking_node_ids(tree: ast.AST) -> set[int]:
    guarded: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            for child in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                guarded.add(id(child))
    return guarded


def _check_init_exports_parity(root: Path, init_path: Path) -> list[str]:
    rel = init_path.relative_to(root).as_posix()
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    dunder_all: list[str] | None = None
    exports_keys: set[str] | None = None

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    dunder_all = _extract_string_list(stmt.value)
                elif (
                    isinstance(target, ast.Name)
                    and target.id == "_EXPORTS"
                    and isinstance(stmt.value, ast.Dict)
                ):
                    exports_keys = {
                        key.value
                        for key in stmt.value.keys
                        if isinstance(key, ast.Constant) and isinstance(key.value, str)
                    }
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "_EXPORTS"
            and isinstance(stmt.value, ast.Dict)
        ):
            exports_keys = {
                key.value
                for key in stmt.value.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            }

    if exports_keys is not None:
        if dunder_all is None:
            return [f"{rel} defines `_EXPORTS` without a literal `__all__` list."]
        all_set = set(dunder_all)
        if exports_keys != all_set:
            missing = sorted(all_set - exports_keys)
            extra = sorted(exports_keys - all_set)
            return [
                f"{rel} `_EXPORTS` keys drifted from `__all__` (missing={missing}, extra={extra})."
            ]
    return []


def _iter_source_py_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for source_root in SOURCE_ROOTS:
        base = root / source_root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(root)
            if any(part in EXCLUDED_PARTS or part.endswith(".egg-info") for part in rel.parts):
                continue
            if path.name.startswith("test_") or path.name.endswith("_test.py"):
                continue
            files.append(path)
    return files


def _check_file_imports_resolve(
    root: Path, py_path: Path, checked_roots: frozenset[str]
) -> list[str]:
    errors: list[str] = []
    rel = py_path.relative_to(root)
    rel_posix = rel.as_posix()
    package = ".".join(rel.parts[:-1])
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    tc_ids = _type_checking_node_ids(tree)

    for node in ast.walk(tree):
        if id(node) in tc_ids:
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in checked_roots:
                    continue
                try:
                    importlib.import_module(alias.name)
                except Exception as exc:
                    errors.append(
                        f"{rel_posix}:{node.lineno} cannot import `{alias.name}` "
                        f"({type(exc).__name__}: {exc})"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            if node.level:
                if not package:
                    continue
                try:
                    mod_name = importlib.util.resolve_name("." * node.level + mod_name, package)
                except Exception as exc:
                    errors.append(
                        f"{rel_posix}:{node.lineno} invalid relative import "
                        f"({type(exc).__name__}: {exc})"
                    )
                    continue
            if not mod_name or mod_name.split(".")[0] not in checked_roots:
                continue
            try:
                mod = importlib.import_module(mod_name)
            except Exception as exc:
                errors.append(
                    f"{rel_posix}:{node.lineno} cannot import module `{mod_name}` "
                    f"({type(exc).__name__}: {exc})"
                )
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                try:
                    getattr(mod, alias.name)
                except AttributeError:
                    try:
                        importlib.import_module(f"{mod_name}.{alias.name}")
                    except Exception as exc:
                        errors.append(
                            f"{rel_posix}:{node.lineno} missing symbol "
                            f"`{mod_name}.{alias.name}` ({type(exc).__name__}: {exc})"
                        )
                except Exception as exc:
                    errors.append(
                        f"{rel_posix}:{node.lineno} failed resolving "
                        f"`{mod_name}.{alias.name}` ({type(exc).__name__}: {exc})"
                    )
    return errors


def _invoke_cli_help(label: str, target: str, argv_tail: tuple[str, ...]) -> list[str]:
    errors: list[str] = []
    mod_name, attr_name = target.split(":", 1)
    try:
        fn = getattr(importlib.import_module(mod_name), attr_name)
    except Exception as exc:
        return [f"Failed to load script `{label}` ({target}): {type(exc).__name__}: {exc}"]
    old_argv = sys.argv[:]
    buf = io.StringIO()
    try:
        sys.argv = [label, *argv_tail]
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                fn()
            except SystemExit as exc:
                if exc.code not in (0, None):
                    errors.append(f"Script `{label} {' '.join(argv_tail)}` exited with {exc.code}.")
            else:
                errors.append(
                    f"Script `{label} {' '.join(argv_tail)}` returned without SystemExit(0)."
                )
        if not buf.getvalue().strip():
            errors.append(f"Script `{label} {' '.join(argv_tail)}` produced empty output.")
    except Exception as exc:
        errors.append(f"Script `{label} {' '.join(argv_tail)}` raised {type(exc).__name__}: {exc}")
    finally:
        sys.argv = old_argv
    return errors


def check_runtime_imports_and_cli(root: Path) -> list[str]:
    errors: list[str] = []
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

    source_files = _iter_source_py_files(root)
    init_files = [path for path in source_files if path.name == "__init__.py"]
    for init_path in init_files:
        errors.extend(_check_init_exports_parity(root, init_path))

    checked_roots = frozenset((*SOURCE_ROOTS, *EXPECTED_GIT_DEPS.keys()))
    root_str = str(root.resolve())
    inserted = False
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
        inserted = True

    try:
        for init_path in init_files:
            rel = init_path.relative_to(root)
            mod_name = ".".join(rel.parts[:-1])
            try:
                mod = importlib.import_module(mod_name)
            except Exception as exc:
                errors.append(f"Failed to import `{mod_name}`: {type(exc).__name__}: {exc}")
                continue
            for export_name in getattr(mod, "__all__", ()):
                try:
                    getattr(mod, export_name)
                except Exception as exc:
                    errors.append(
                        f"Failed to resolve `{mod_name}.{export_name}`: {type(exc).__name__}: {exc}"
                    )

        for py_path in source_files:
            errors.extend(_check_file_imports_resolve(root, py_path, checked_roots))

        manifest = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        scripts: dict[str, str] = manifest.get("project", {}).get("scripts", {})
        for script_name, target in sorted(scripts.items()):
            errors.extend(_invoke_cli_help(script_name, target, ("--help",)))
        for target, argv_tail in EXTRA_CLI_HELP_INVOCATIONS:
            errors.extend(_invoke_cli_help("jaxtar", target, argv_tail))
    finally:
        if inserted and root_str in sys.path:
            sys.path.remove(root_str)

    return errors


def check_registry_contracts(root: Path) -> list[str]:
    """Validate blueprint YAML presets and puzzle/benchmark/algorithm registry integrity offline."""
    errors: list[str] = []
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    root_str = str(root.resolve())
    inserted = False
    if not sys.path or sys.path[0] != root_str:
        sys.path.insert(0, root_str)
        inserted = True

    try:
        from config.algorithm_registry import SEARCH_ALGORITHM_CATALOG
        from config.benchmark_registry import benchmark_bundles
        from config.puzzle_registry import puzzle_bundles
        from neural_util.blueprint import load_blueprint

        blueprints_dir = root / "neural_util" / "blueprints"
        yaml_paths = sorted(blueprints_dir.rglob("*.yaml")) if blueprints_dir.is_dir() else []
        if not yaml_paths:
            errors.append("No YAML blueprint presets found under `neural_util/blueprints/`.")
        for yaml_path in yaml_paths:
            try:
                load_blueprint(str(yaml_path))
            except Exception as exc:
                rel = yaml_path.relative_to(root).as_posix()
                errors.append(f"Invalid blueprint preset `{rel}`: {type(exc).__name__}: {exc}")

        for bench_name, bench_bundle in sorted(benchmark_bundles.items()):
            if bench_bundle.puzzle_name not in puzzle_bundles:
                errors.append(
                    f"Benchmark `{bench_name}` references unknown puzzle_name "
                    f"`{bench_bundle.puzzle_name}`."
                )

        for puzzle_name, puzzle_bundle in sorted(puzzle_bundles.items()):
            eval_bench = puzzle_bundle.eval_benchmark
            if eval_bench is not None and eval_bench not in benchmark_bundles:
                errors.append(
                    f"Puzzle `{puzzle_name}` references unknown eval_benchmark `{eval_bench}`."
                )

        if not SEARCH_ALGORITHM_CATALOG:
            errors.append("SEARCH_ALGORITHM_CATALOG must not be empty.")
        seen_python_ids: set[str] = set()
        seen_cli_subcommands: set[str] = set()
        for entry in SEARCH_ALGORITHM_CATALOG:
            if entry.python_id in seen_python_ids:
                errors.append(f"Duplicate SEARCH_ALGORITHM_CATALOG python_id `{entry.python_id}`.")
            seen_python_ids.add(entry.python_id)
            if entry.cli_subcommand in seen_cli_subcommands:
                errors.append(
                    f"Duplicate SEARCH_ALGORITHM_CATALOG cli_subcommand `{entry.cli_subcommand}`."
                )
            seen_cli_subcommands.add(entry.cli_subcommand)
    except Exception as exc:
        errors.append(f"Failed loading registry modules: {type(exc).__name__}: {exc}")
    finally:
        if inserted and root_str in sys.path:
            sys.path.remove(root_str)

    return errors


def check_checkout_alignment(root: Path, *, branch: str | None = None) -> list[str]:
    """Compare against the local tracking ref only, without fetching."""
    if not (root / ".git").exists():
        return []
    try:
        # Source archives and single-branch clones may lack the tracking ref.
        ref = subprocess.run(
            ["git", "show-ref", "--verify", "--quiet", "refs/remotes/origin/main"],
            cwd=root,
            check=False,
            timeout=10,
        )
        if ref.returncode == 1:
            return []
        ref.check_returncode()
        counts = subprocess.check_output(
            ["git", "rev-list", "--left-right", "--count", "HEAD...refs/remotes/origin/main"],
            cwd=root,
            text=True,
            timeout=10,
        )
        ahead, behind = map(int, counts.split())
        if branch is None:
            branch = subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=root,
                text=True,
                timeout=10,
            ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"{root.name}: cannot check origin/main alignment: {exc}"]
    if behind:
        return [f"{root.name} ({branch}) is {behind} commit(s) behind origin/main; check the base."]
    if ahead and branch == "main":
        return [
            f"{root.name} (main) is {ahead} commit(s) ahead of origin/main; check local commits."
        ]
    if not ahead and branch not in {"main", "HEAD"}:
        return [f"{root.name} ({branch}) is already included in origin/main; check the branch."]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory",
    )
    parser.add_argument(
        "--check-upstream-main",
        action="store_true",
        help="Query remote upstream main branches via `git ls-remote` and verify uv.lock matches HEAD",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip upstream network checks and local origin/main warnings while keeping editable lock warnings",
    )
    args = parser.parse_args()
    root = args.root.resolve()

    errors: list[str] = []
    errors.extend(check_pyproject_contracts(root))
    errors.extend(check_version_consistency(root))
    errors.extend(
        check_lockfile_main_commits(
            root,
            check_upstream_main=args.check_upstream_main and not args.offline,
        )
    )
    errors.extend(check_runtime_imports_and_cli(root))
    errors.extend(check_registry_contracts(root))
    warnings = check_editable_git_dep_alignment(root, check_checkout=not args.offline)
    if not args.offline:
        warnings.extend(check_checkout_alignment(root))

    if warnings:
        print(f"Runtime contract warnings ({len(warnings)}):", file=sys.stderr)
        for warn in warnings:
            print(f"  - {warn}", file=sys.stderr)

    if errors:
        print(f"Runtime contract violations ({len(errors)}):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"Runtime contracts OK ({root.name}: {len(_iter_source_py_files(root))} files verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
