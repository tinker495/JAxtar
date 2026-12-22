#!/usr/bin/env python3
"""Verify standalone dependency, import-symbol, lazy-export, and CLI contracts."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from xtructure_repo_checks.runtime_contracts import (
    check_accelerator_extra,
    check_file_imports_resolve,
    check_init_exports_parity,
    check_version_consistency,
    export_locked_packages,
    has_cuda_tpu_conflicts,
    iter_source_py_files,
    normalize_dep,
)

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
EXTRA_CLI_HELP_INVOCATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("JAxtar.entrypoints:cli", ("test", "--help")),
    ("JAxtar.entrypoints:cli", ("benchmark", "--help")),
    ("JAxtar.entrypoints:cli", ("distance-train", "--help")),
)


def check_pyproject_contracts(root: Path) -> list[str]:
    """Verify packaging separation between published base deps, extras, and local CUDA defaults.

    Author: tinker495 (Xtructure#139 port)
    Rationale: Keep `[project].dependencies` free of CUDA/TPU plugins so TPU and pre-installed
    JAX installs never pull CUDA wheels, while `[dependency-groups].cuda` + `default-groups`
    keep local repository `uv sync` defaulting to Linux CUDA without polluting downstream packages.
    """
    errors: list[str] = []
    manifest = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = manifest.get("project", {})
    deps: list[str] = list(project.get("dependencies", ()))
    normalized = [normalize_dep(dep) for dep in deps]

    if not any(dep.startswith("jax>=0.11.2") and ";" not in dep for dep in normalized):
        errors.append(
            "pyproject.toml must declare base `jax>=0.11.2` without accelerator extras "
            "or platform markers in [project].dependencies."
        )

    for raw, norm in zip(deps, normalized):
        if norm.startswith(("jax[cuda]", "jax[tpu]", "jax-cuda", "libtpu", "nvidia-")):
            errors.append(
                f"pyproject.toml [project].dependencies must not declare accelerator plugin `{raw}`; "
                "move backend plugins to [project.optional-dependencies]."
            )

    optional = project.get("optional-dependencies", {})
    errors.extend(
        check_accelerator_extra(
            optional,
            "cuda",
            "jax[cuda]>=0.11.2",
            ("jax[tpu]", "libtpu"),
            "TPU",
        )
    )
    errors.extend(
        check_accelerator_extra(
            optional,
            "tpu",
            "jax[tpu]>=0.11.2",
            ("jax[cuda]", "jax-cuda", "nvidia-"),
            "CUDA",
        )
    )

    for forbidden_extra in ("gpu", "benchmark", "logging", "train"):
        if forbidden_extra in optional:
            errors.append(
                f"pyproject.toml must not define optional extra `{forbidden_extra}`; "
                "fold runtime dependencies into [project].dependencies."
            )

    dep_groups = manifest.get("dependency-groups", {})
    cuda_group_raw = dep_groups.get("cuda") if isinstance(dep_groups, dict) else None
    cuda_group = (
        [normalize_dep(dep) for dep in cuda_group_raw] if isinstance(cuda_group_raw, list) else []
    )
    if not any(dep.startswith("jax[cuda]>=0.11.2;sys_platform=='linux'") for dep in cuda_group):
        errors.append(
            "pyproject.toml [dependency-groups].cuda must declare "
            "`jax[cuda]>=0.11.2; sys_platform == 'linux'` for default local Linux `uv sync`."
        )
    if any(dep.startswith(("jax[tpu]", "libtpu")) for dep in cuda_group):
        errors.append("pyproject.toml [dependency-groups].cuda must not include TPU packages.")

    uv_cfg = manifest.get("tool", {}).get("uv", {})
    default_groups = uv_cfg.get("default-groups") if isinstance(uv_cfg, dict) else None
    if not isinstance(default_groups, list) or not {"dev", "cuda"}.issubset(
        g for g in default_groups if isinstance(g, str)
    ):
        errors.append(
            "pyproject.toml [tool.uv].default-groups must include both `'dev'` and `'cuda'` "
            "so local `uv sync` installs Linux CUDA by default."
        )

    has_extra_conflict, has_group_conflict = has_cuda_tpu_conflicts(manifest)
    if not has_extra_conflict:
        errors.append(
            "pyproject.toml [tool.uv].conflicts must declare `{ extra = 'cuda' }` and "
            "`{ extra = 'tpu' }` as mutually exclusive."
        )
    if not has_group_conflict:
        errors.append(
            "pyproject.toml [tool.uv].conflicts must declare `{ group = 'cuda' }` and "
            "`{ extra = 'tpu' }` as mutually exclusive."
        )

    uv_sources = uv_cfg.get("sources", {}) if isinstance(uv_cfg, dict) else {}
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


def check_accelerator_lock_separation(root: Path) -> list[str]:
    """Verify locked uv resolutions keep package base/TPU/CI CUDA-free while default uv sync uses CUDA.

    Author: tinker495 (Xtructure#139 port)
    Rationale: Regression guard ensuring `uv.lock` resolves five intended environments without
    accidental CUDA/TPU cross-contamination, and rejects mixed CUDA+TPU selections under uv.
    """
    if not (root / "uv.lock").is_file():
        return ["uv.lock is missing."]
    errors: list[str] = []
    cases: tuple[
        tuple[
            str,
            bool,
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
        ],
        ...,
    ] = (
        (
            "package base (--no-default-groups)",
            True,
            (),
            (),
            ("jax", "jaxlib"),
            (),
            ("jax-cuda", "nvidia-", "libtpu"),
        ),
        (
            "TPU extra (--no-default-groups --extra tpu)",
            True,
            ("tpu",),
            (),
            ("jax", "jaxlib"),
            ("libtpu",),
            ("jax-cuda", "nvidia-"),
        ),
        (
            "CUDA extra (--no-default-groups --extra cuda)",
            True,
            ("cuda",),
            (),
            ("jax", "jaxlib"),
            ("jax-cuda",),
            ("libtpu",),
        ),
        (
            "local default (uv sync)",
            False,
            (),
            (),
            ("jax", "jaxlib"),
            ("jax-cuda",),
            ("libtpu",),
        ),
        (
            "CPU CI dev (--no-default-groups --group dev)",
            True,
            (),
            ("dev",),
            ("jax", "jaxlib"),
            (),
            ("jax-cuda", "nvidia-", "libtpu"),
        ),
    )
    conflict_cases: tuple[tuple[str, bool, tuple[str, ...]], ...] = (
        ("--no-default-groups --extra cuda --extra tpu", True, ("cuda", "tpu")),
        ("default cuda group + --extra tpu", False, ("tpu",)),
    )
    try:
        for (
            label,
            no_default_groups,
            extras,
            groups,
            required_exact,
            required_prefixes,
            forbidden_prefixes,
        ) in cases:
            code, pkgs, detail = export_locked_packages(
                root, extras=extras, groups=groups, no_default_groups=no_default_groups
            )
            if code != 0:
                errors.append(f"`uv export` for {label} failed (exit {code}): {detail}")
                continue
            missing = [pkg for pkg in required_exact if pkg not in pkgs]
            missing.extend(
                prefix
                for prefix in required_prefixes
                if not any(pkg.startswith(prefix) for pkg in pkgs)
            )
            if missing:
                errors.append(f"{label} locked resolution must include: " + ", ".join(missing))
            leaked = sorted(pkg for pkg in pkgs if pkg.startswith(forbidden_prefixes))
            if leaked:
                errors.append(
                    f"{label} locked resolution must not pull forbidden packages: "
                    + ", ".join(leaked)
                )

        for label, no_default_groups, extras in conflict_cases:
            conflict_code, _, _ = export_locked_packages(
                root, extras=extras, no_default_groups=no_default_groups
            )
            if conflict_code == 0:
                errors.append(
                    f"`uv export` for {label} unexpectedly succeeded; "
                    "CUDA and TPU must conflict in uv.lock."
                )
    except FileNotFoundError:
        return ["`uv` executable is required to verify accelerator lock separation."]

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

    source_files = iter_source_py_files(root, SOURCE_ROOTS)
    init_files = [path for path in source_files if path.name == "__init__.py"]
    for init_path in init_files:
        errors.extend(check_init_exports_parity(root, init_path))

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
            errors.extend(check_file_imports_resolve(root, py_path, checked_roots))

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
    errors.extend(check_accelerator_lock_separation(root))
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

    print(
        f"Runtime contracts OK ({root.name}: {len(iter_source_py_files(root, SOURCE_ROOTS))} files verified)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
