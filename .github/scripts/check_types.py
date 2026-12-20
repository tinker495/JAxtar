"""Compare full-product ty diagnostics with the actual PR target revision."""

import argparse
import io
import json
import os
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
from collections import Counter
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict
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


def _can_reuse_current_interpreter(root: Path, target: Path) -> bool:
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
    return (
        root_pyproject.read_bytes() == target_pyproject.read_bytes()
        and root_lock.read_bytes() == target_lock.read_bytes()
    )


def target_interpreter(root: Path, target: Path) -> Path:
    if _can_reuse_current_interpreter(root, target):
        print(
            "Target dependencies: reusing current interpreter (unchanged pyproject.toml and uv.lock)",
            flush=True,
        )
        return Path(sys.executable)
    manifest = tomllib.loads((target / "pyproject.toml").read_text())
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
        print("Target dependencies: using the target revision's uv.lock", flush=True)
    else:
        print("Target has no uv.lock; resolving its dependency declarations", flush=True)
    if "dependency-groups" in manifest and "dev" in manifest["dependency-groups"]:
        command.extend(["--group", "dev"])
    elif (
        "optional-dependencies" in manifest["project"]
        and "dev" in manifest["project"]["optional-dependencies"]
    ):
        command.extend(["--extra", "dev"])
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
