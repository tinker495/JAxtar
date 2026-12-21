"""Compare full-product ty diagnostics with the actual PR target revision."""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
from collections import Counter
from importlib.metadata import distributions, version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict
from urllib.parse import unquote, urlsplit

EDITABLE_DEPENDENCY_PACKAGES: tuple[str, ...] = ("xtructure", "puxle")


class Diagnostic(TypedDict):
    path: str
    line: int
    column: int
    name: str
    description: str
    severity: str
    baselined: bool


def _editable_search_paths(interpreter: Path) -> list[Path]:
    if interpreter.parent.parent.resolve() != Path(sys.prefix).resolve():
        return []
    paths: list[Path] = []
    for package in EDITABLE_DEPENDENCY_PACKAGES:
        spec = find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            continue
        pkg_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
        if "site-packages" in pkg_dir.parts or "dist-packages" in pkg_dir.parts:
            continue
        parent = pkg_dir.parent
        if parent not in paths:
            paths.append(parent)
    return paths


def check(root: Path, interpreter: Path) -> list[Diagnostic]:
    search_paths = _editable_search_paths(interpreter)
    command = [
        sys.executable,
        "-m",
        "ty",
        "check",
        "--config-file",
        "ty.toml",
        "--python",
        str(interpreter),
        "--output-format=sarif",
    ]
    for search_path in search_paths:
        command.extend(["--extra-search-path", str(search_path)])
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
    print(result.stderr, file=sys.stderr, end="")
    if result.returncode not in (0, 1):
        raise RuntimeError(f"ty failed with exit code {result.returncode}")
    (run,) = json.loads(result.stdout)["runs"]
    diagnostics: list[Diagnostic] = []
    for error in run["results"]:
        location = error["locations"][0]["physicalLocation"]
        uri = urlsplit(location["artifactLocation"]["uri"])
        if uri.scheme != "file":
            raise ValueError(f"Expected a file URI in ty output: {uri.geturl()}")
        path = Path(unquote(uri.path)).relative_to(root)
        region = location["region"]
        description = (
            error["message"]["text"]
            .replace(str(interpreter.parent.parent), "<python-environment>")
            .replace(str(root), "<repository>")
        )
        for search_path in search_paths:
            description = description.replace(str(search_path), "<python-environment>")
        diagnostics.append(
            Diagnostic(
                path=path.as_posix(),
                line=region["startLine"],
                column=region["startColumn"],
                name=error["ruleId"],
                description=description,
                severity=error["level"],
                baselined=False,
            )
        )
    if result.returncode == 1 and not diagnostics:
        raise RuntimeError("ty failed without reporting diagnostics")
    return diagnostics


def _has_editable_or_project_site_packages() -> bool:
    """Return True if site-packages contains editable `.pth` hooks or an installed JAxtar copy."""
    seen_dirs: set[Path] = set()
    for key in ("purelib", "platlib"):
        raw = sysconfig.get_paths().get(key)
        if not raw:
            continue
        site_dir = Path(raw).resolve()
        if site_dir in seen_dirs or not site_dir.is_dir():
            continue
        seen_dirs.add(site_dir)
        if (site_dir / "JAxtar").exists():
            return True
        for pth in site_dir.glob("*.pth"):
            if pth.name.startswith("__editable__"):
                return True
            try:
                text = pth.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.startswith(("import ", "import\t")):
                    if "editable" in stripped:
                        return True
                    continue
                candidate = Path(stripped)
                resolved = (
                    candidate.resolve()
                    if candidate.is_absolute()
                    else (site_dir / candidate).resolve()
                )
                if resolved != site_dir and not resolved.is_relative_to(site_dir):
                    return True
    return False


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _normalize_git_url(url: str) -> str:
    parsed = urlsplit(url)
    path = parsed.path.rstrip("/")
    if path.endswith(".git"):
        path = path[:-4]
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}"


def _versions_match(installed_version: str, locked_version: str) -> bool:
    if installed_version == locked_version:
        return True
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:
        return False
    try:
        return Version(installed_version) == Version(locked_version)
    except InvalidVersion:
        return False


def _distribution_matches_locked_package(
    installed_version: str,
    direct_url: dict[str, Any] | None,
    locked: dict[str, Any],
) -> bool:
    locked_version = locked.get("version")
    if not isinstance(locked_version, str) or not _versions_match(
        installed_version, locked_version
    ):
        return False
    source = locked.get("source")
    if not isinstance(source, dict):
        return False
    if "registry" in source:
        return direct_url is None
    if "git" in source:
        git_spec = source["git"]
        if not isinstance(git_spec, str) or not isinstance(direct_url, dict):
            return False
        if "dir_info" in direct_url or "archive_info" in direct_url:
            return False
        locked_commit = urlsplit(git_spec).fragment
        vcs_info = direct_url.get("vcs_info")
        direct_repo_url = direct_url.get("url")
        if (
            not locked_commit
            or not isinstance(vcs_info, dict)
            or vcs_info.get("vcs") != "git"
            or vcs_info.get("commit_id") != locked_commit
            or not isinstance(direct_repo_url, str)
        ):
            return False
        return _normalize_git_url(direct_repo_url) == _normalize_git_url(git_spec)
    return False


def _installed_distributions_match_lock(
    manifest: dict[str, Any], lock_data: dict[str, Any]
) -> bool:
    """Return True iff every installed dist matches uv.lock without local/editable overrides."""
    project = manifest.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("name"), str):
        return False
    root_project_name = _normalize_dist_name(project["name"])
    packages = lock_data.get("package")
    if not isinstance(packages, list):
        return False
    root_entry: dict[str, Any] | None = None
    locked_by_name: dict[str, list[dict[str, Any]]] = {}
    for pkg in packages:
        if not isinstance(pkg, dict) or not isinstance(pkg.get("name"), str):
            return False
        norm_name = _normalize_dist_name(pkg["name"])
        source = pkg.get("source")
        if isinstance(source, dict) and source in (
            {"editable": "."},
            {"virtual": "."},
            {"directory": "."},
        ):
            if norm_name == root_project_name:
                root_entry = pkg
                continue
            return False
        if norm_name == root_project_name:
            root_entry = pkg
            continue
        locked_by_name.setdefault(norm_name, []).append(pkg)
    if root_entry is None:
        return False

    installed_names: set[str] = set()
    for dist in distributions():
        raw_name = dist.metadata["Name"]
        if not raw_name or not isinstance(dist.version, str):
            return False
        norm_name = _normalize_dist_name(raw_name)
        if norm_name == root_project_name or norm_name in installed_names:
            return False
        candidates = locked_by_name.get(norm_name)
        if not candidates:
            return False
        raw_direct_url = dist.read_text("direct_url.json")
        direct_url: dict[str, Any] | None = None
        if raw_direct_url is not None:
            try:
                parsed = json.loads(raw_direct_url)
            except json.JSONDecodeError:
                return False
            if not isinstance(parsed, dict) or "dir_info" in parsed or "archive_info" in parsed:
                return False
            direct_url = parsed
        if not any(
            _distribution_matches_locked_package(dist.version, direct_url, candidate)
            for candidate in candidates
        ):
            return False
        installed_names.add(norm_name)

    if not installed_names:
        return False

    required_entries: list[Any] = []
    deps = root_entry.get("dependencies")
    if isinstance(deps, list):
        required_entries.extend(deps)
    dev_deps = root_entry.get("dev-dependencies")
    if isinstance(dev_deps, dict) and isinstance(dev_deps.get("dev"), list):
        required_entries.extend(dev_deps["dev"])
    for entry in required_entries:
        if not isinstance(entry, dict) or "marker" in entry:
            continue
        dep_name = entry.get("name")
        if isinstance(dep_name, str) and _normalize_dist_name(dep_name) not in installed_names:
            return False
    return True


def _uv_sync_command(target: Path, manifest: dict[str, Any]) -> list[str]:
    command = [
        "uv",
        "sync",
        "--quiet",
        "--no-install-project",
        "--project",
        str(target),
        "--python",
        sys.executable,
    ]
    if (target / "uv.lock").is_file():
        command.append("--locked")
    dep_groups = manifest.get("dependency-groups")
    project = manifest.get("project")
    if isinstance(dep_groups, dict) and "dev" in dep_groups:
        command.extend(["--no-default-groups", "--group", "dev"])
    elif (
        isinstance(project, dict)
        and isinstance(project.get("optional-dependencies"), dict)
        and "dev" in project["optional-dependencies"]
    ):
        command.extend(["--extra", "dev"])
    return command


def _can_reuse_current_interpreter(root: Path, target: Path) -> bool:
    if sys.prefix == sys.base_prefix:
        return False
    if _has_editable_or_project_site_packages():
        return False
    if _editable_search_paths(Path(sys.executable)):
        return False
    root_pyproject = root / "pyproject.toml"
    target_pyproject = target / "pyproject.toml"
    root_lock = root / "uv.lock"
    target_lock = target / "uv.lock"
    if not (
        root_pyproject.is_file()
        and target_pyproject.is_file()
        and root_lock.is_file()
        and target_lock.is_file()
    ):
        return False
    if (
        root_pyproject.read_bytes() != target_pyproject.read_bytes()
        or root_lock.read_bytes() != target_lock.read_bytes()
    ):
        return False
    try:
        manifest = tomllib.loads(target_pyproject.read_text(encoding="utf-8"))
        lock_data = tomllib.loads(target_lock.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    if not _installed_distributions_match_lock(manifest, lock_data):
        return False
    check_command = _uv_sync_command(target, manifest)
    check_command[2:2] = ["--check", "--offline"]
    try:
        result = subprocess.run(
            check_command,
            cwd=target,
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": sys.prefix},
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return result.returncode == 0


def target_interpreter(root: Path, target: Path) -> Path:
    if _can_reuse_current_interpreter(root, target):
        print(
            "Target dependencies: reusing current interpreter (locked environment verified)",
            flush=True,
        )
        return Path(sys.executable)
    manifest = tomllib.loads((target / "pyproject.toml").read_text(encoding="utf-8"))
    command = _uv_sync_command(target, manifest)
    if (target / "uv.lock").is_file():
        print("Target dependencies: using the target revision's uv.lock", flush=True)
    else:
        print("Target has no uv.lock; resolving its dependency declarations", flush=True)
    subprocess.run(
        command,
        cwd=target,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(target / ".venv")},
        check=True,
    )
    return target / ".venv" / "bin" / "python"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="PR target revision")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    base = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{args.base}^{{commit}}"],
        cwd=root,
        text=True,
    ).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    print(f"ty {version('ty')} | target={base} | head={head}")
    with TemporaryDirectory(prefix="ty-pr-") as directory:
        target = Path(directory) / "target"
        target.mkdir()
        archive = subprocess.check_output(["git", "archive", base], cwd=root)
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(target, filter="data")
        # Keep the checker/config fixed while loading each revision's dependencies.
        (target / "ty.toml").write_bytes((root / "ty.toml").read_bytes())
        previous = check(target, target_interpreter(root, target))
        current = check(root, Path(sys.executable))
    renamed = subprocess.check_output(
        ["git", "diff", "--name-status", "-z", "--find-renames", "--diff-filter=R", base, head],
        cwd=root,
        text=True,
    ).split("\0")[:-1]
    paths = dict(zip(renamed[1::3], renamed[2::3], strict=True))
    for error in previous:
        if error["path"] in paths:
            error["path"] = paths[error["path"]]
    # Count identical diagnostics: line movement is harmless, additional copies are new.
    remaining = Counter(
        (error["path"], error["name"], error["description"], error["severity"])
        for error in previous
    )
    for error in current:
        key = (error["path"], error["name"], error["description"], error["severity"])
        if remaining[key] > 0:
            error["baselined"] = True
            remaining[key] -= 1
    new = [error for error in current if not error["baselined"] and error["severity"] == "error"]
    for error in current:
        label = "EXISTING" if error["baselined"] else "NEW"
        print(
            f"{label} {error['path']}:{error['line']}:{error['column']} "
            f"[{error['name']}] {error['description']}"
        )
    print(f"Diagnostics: target={len(previous)}, current={len(current)}, new={len(new)}")
    print(f"New diagnostics gate: {'FAIL' if new else 'PASS'}")
    print(f"Full type check: {'FAIL' if current else 'PASS'}")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
