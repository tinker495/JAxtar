"""Pure ``hf://`` URI parser, declarative checkpoint manifest loader, and HF Hub cache resolver."""

from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import huggingface_hub
import huggingface_hub.constants
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MANIFEST_SCHEMA_VERSION = 1
_MANIFEST_PATH = Path(__file__).resolve().parent.parent / "config" / "checkpoint_manifest.json"
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ArtifactEntry(BaseModel):
    """Single pinned ``.safetensors`` checkpoint entry in ``checkpoint_manifest.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo_id: str
    filename: str
    revision: str

    @field_validator("repo_id")
    @classmethod
    def _validate_repo_id(cls, value: str) -> str:
        parts = value.split("/")
        if len(parts) != 2 or not all(
            _REPO_SEGMENT_RE.match(part) and part not in (".", "..") for part in parts
        ):
            raise ValueError(f"Invalid HF repo_id: {value!r}")
        return value

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        _validate_model_subpath(value)
        return value

    @field_validator("revision")
    @classmethod
    def _validate_revision(cls, value: str) -> str:
        if not _REVISION_RE.match(value):
            raise ValueError(
                f"Manifest artifact revision must be a 40-char lowercase hex SHA, got {value!r}."
            )
        return value


class RoleCatalog(BaseModel):
    """Role-indexed alias mapping to artifact IDs for one concrete puzzle key."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    heuristic: dict[str, str] = Field(default_factory=dict)
    qfunction: dict[str, str] = Field(default_factory=dict)


class CheckpointManifest(BaseModel):
    """Validated declarative checkpoint catalog for JAxtar."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int
    artifacts: dict[str, ArtifactEntry]
    catalog: dict[str, RoleCatalog]

    @model_validator(mode="after")
    def _validate_references(self) -> CheckpointManifest:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported checkpoint_manifest.json schema_version: {self.schema_version!r}"
            )
        for puzzle_key, role_catalog in self.catalog.items():
            for role_name, aliases in (
                ("heuristic", role_catalog.heuristic),
                ("qfunction", role_catalog.qfunction),
            ):
                for alias, artifact_id in aliases.items():
                    if artifact_id not in self.artifacts:
                        raise ValueError(
                            f"Catalog entry '{puzzle_key}.{role_name}.{alias}' references "
                            f"unknown artifact '{artifact_id}'."
                        )
        return self


@dataclass(frozen=True)
class ParsedHfUri:
    """Parsed components of an explicit ``hf://`` model URI."""

    repo_type: Literal["model"]
    repo_id: str
    revision: str | None
    subpath: str


@dataclass(frozen=True)
class ArtifactProvenance:
    """Resolved remote artifact provenance attached to runtime telemetry."""

    artifact_uri: str
    repo_id: str
    subpath: str
    requested_revision: str | None
    resolved_revision: str | None
    artifact_format: str


def _validate_model_subpath(subpath: str) -> str:
    if not subpath:
        raise ValueError("Remote model URI must include a '.safetensors' subpath.")
    if subpath.startswith("/"):
        raise ValueError(f"Subpath must not start with '/': {subpath!r}")
    if "\\" in subpath:
        raise ValueError(f"Subpath must not contain backslashes: {subpath!r}")
    for segment in subpath.split("/"):
        if not segment or segment in (".", ".."):
            raise ValueError(f"Subpath contains invalid path segment: {subpath!r}")
    if not subpath.endswith(".safetensors"):
        raise ValueError(
            f"Remote checkpoint subpath must end with '.safetensors', got {subpath!r}."
        )
    return subpath


def parse_hf_uri(uri: str) -> ParsedHfUri:
    """Parse ``hf://<owner>/<repo>[@<revision>]/<subpath>.safetensors`` without network calls."""
    if not isinstance(uri, str) or not uri.startswith("hf://"):
        raise ValueError(f"Expected an 'hf://' URI, got {uri!r}.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in uri):
        raise ValueError("HF URI must not contain control characters.")
    if "\\" in uri:
        raise ValueError(f"HF URI must not contain backslashes: {uri!r}")

    remainder = uri[len("hf://") :]
    if remainder.startswith("datasets/"):
        raise ValueError(
            f"Expected a model 'hf://<owner>/<repo>/...' URI, got dataset URI: {uri!r}"
        )

    parts = remainder.split("/", 2)
    if len(parts) < 3:
        raise ValueError(
            f"HF model URI must include '<owner>/<repo>/<subpath>.safetensors': {uri!r}"
        )
    owner, repo_and_rev, subpath_raw = parts

    if not owner or not _REPO_SEGMENT_RE.match(owner) or owner in (".", ".."):
        raise ValueError(f"Invalid HF owner in URI: {uri!r}")

    if "@" in repo_and_rev:
        repo, revision = repo_and_rev.split("@", 1)
        if not revision or any(ch in revision for ch in ("/", "\\", "@")):
            raise ValueError(f"Invalid HF revision in URI: {uri!r}")
    else:
        repo, revision = repo_and_rev, None

    if not repo or not _REPO_SEGMENT_RE.match(repo) or repo in (".", ".."):
        raise ValueError(f"Invalid HF repository name in URI: {uri!r}")

    subpath = _validate_model_subpath(subpath_raw)
    return ParsedHfUri(
        repo_type="model",
        repo_id=f"{owner}/{repo}",
        revision=revision,
        subpath=subpath,
    )


def hf_hub_cache_root() -> Path:
    """Resolve the active ``HF_HUB_CACHE`` directory dynamically from environment variables."""
    if configured := os.environ.get("HF_HUB_CACHE"):
        return Path(configured).expanduser().resolve()
    if hf_home := os.environ.get("HF_HOME"):
        return (Path(hf_home).expanduser() / "hub").resolve()
    return Path(huggingface_hub.constants.HF_HUB_CACHE).expanduser().resolve()


def is_path_in_hf_cache(path: str | os.PathLike[str]) -> bool:
    """Return whether ``path`` resolves inside ``HF_HUB_CACHE``."""
    return Path(path).expanduser().resolve().is_relative_to(hf_hub_cache_root())


@lru_cache(maxsize=1)
def load_checkpoint_manifest() -> CheckpointManifest:
    """Load and validate ``JAxtar/config/checkpoint_manifest.json`` independently of CWD."""
    raw = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    return CheckpointManifest.model_validate(raw)


def normalize_concrete_puzzle_key(bundle_name: str, puzzle: Any) -> str:
    """Resolve the concrete manifest catalog key for ``bundle_name`` and ``puzzle``."""
    puzzle_size = getattr(puzzle, "size", None)
    if isinstance(puzzle_size, int) and not isinstance(puzzle_size, bool):
        base_name = re.sub(r"-\d+$", "", bundle_name)
        return f"{base_name}-{puzzle_size}"
    return bundle_name


def resolve_manifest_catalog(
    bundle_name: str,
    puzzle: Any,
    role: Literal["heuristic", "qfunction"],
) -> dict[str, ArtifactEntry]:
    """Return alias -> :class:`ArtifactEntry` mappings for a concrete puzzle and role."""
    manifest = load_checkpoint_manifest()
    key = normalize_concrete_puzzle_key(bundle_name, puzzle)
    role_catalog = manifest.catalog.get(key)
    if role_catalog is None:
        return {}
    mapping = role_catalog.heuristic if role == "heuristic" else role_catalog.qfunction
    return {alias: manifest.artifacts[artifact_id] for alias, artifact_id in mapping.items()}


def _extract_resolved_revision(downloaded_path: Path, requested_revision: str | None) -> str | None:
    if requested_revision is not None and _REVISION_RE.match(requested_revision):
        return requested_revision
    parts = downloaded_path.parts
    for idx, part in enumerate(parts[:-1]):
        if part == "snapshots" and _REVISION_RE.match(parts[idx + 1]):
            return parts[idx + 1]
    return None


def download_artifact(
    repo_id: str,
    filename: str,
    revision: str | None,
) -> tuple[Path, ArtifactProvenance]:
    """Resolve a remote ``.safetensors`` checkpoint into ``HF_HUB_CACHE`` without CWD pollution."""
    uri = (
        f"hf://{repo_id}@{revision}/{filename}"
        if revision is not None
        else f"hf://{repo_id}/{filename}"
    )
    try:
        cached = huggingface_hub.hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename=filename,
            revision=revision,
        )
    except GatedRepoError as exc:
        raise PermissionError(
            f"Access denied for gated Hugging Face checkpoint '{uri}'. "
            "Authenticate with `hf auth login` or set `HF_TOKEN`."
        ) from exc
    except (
        RepositoryNotFoundError,
        RevisionNotFoundError,
        EntryNotFoundError,
        LocalEntryNotFoundError,
    ) as exc:
        rev_note = f" (revision={revision})" if revision else ""
        offline_note = (
            " HF_HUB_OFFLINE=1 is active; unset it or warm the cache online first."
            if os.environ.get("HF_HUB_OFFLINE")
            else ""
        )
        raise FileNotFoundError(
            f"Hugging Face checkpoint not found: '{uri}'{rev_note}.{offline_note}"
        ) from exc

    local_path = Path(cached)
    resolved_revision = _extract_resolved_revision(local_path, revision)
    if revision is None or not _REVISION_RE.match(revision):
        pinned_hint = (
            f" Pin '@{resolved_revision}' for reproducibility."
            if resolved_revision is not None
            else " Pin a 40-char '@<revision>' SHA for reproducibility."
        )
        warnings.warn(
            f"Loaded unpinned Hugging Face checkpoint '{uri}' "
            f"(resolved_revision={resolved_revision!r}).{pinned_hint}",
            UserWarning,
            stacklevel=2,
        )

    provenance = ArtifactProvenance(
        artifact_uri=uri,
        repo_id=repo_id,
        subpath=filename,
        requested_revision=revision,
        resolved_revision=resolved_revision,
        artifact_format="safetensors",
    )
    return local_path, provenance
