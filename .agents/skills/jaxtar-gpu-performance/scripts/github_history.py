"""Read GitHub PR history through the authenticated gh CLI with TLS-safe urllib fallback."""

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Reserve the last result on a single search page to detect a capped report.
MAX_LIMIT = 99
_RETRYABLE_HTTP_CODES = (500, 502, 503, 504)
_TLS_ERROR_MARKERS = ("unknown authority", "x509", "certificate")


def _check_repo(repo: str) -> None:
    valid = re.fullmatch(r"[a-z\d-]+/[\w.-]+", repo, re.IGNORECASE | re.ASCII)
    if not valid or repo.rpartition("/")[2] in {".", ".."}:
        raise ValueError(f"Expected owner/repo, got {repo!r}")


def _load_github_token() -> str | None:
    for env_key in ("GH_TOKEN", "GITHUB_TOKEN"):
        value = os.environ.get(env_key, "").strip()
        if value:
            return value
    creds_path = Path.home() / ".git-credentials"
    if not creds_path.is_file():
        return None
    for line in creds_path.read_text(encoding="utf-8").splitlines():
        if "github.com" not in line:
            continue
        parsed = urllib.parse.urlparse(line.strip())
        if parsed.password:
            return parsed.password
    return None


def _get_via_urllib(endpoint: str, **params):
    url = f"https://api.github.com/{endpoint.lstrip('/')}"
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "jaxtar-pr-history"}
    token = _load_github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(4):
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < 3:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"GitHub GET {endpoint}: HTTP {exc.code}") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"GitHub GET {endpoint}: {exc}") from exc
    raise RuntimeError(f"GitHub GET {endpoint}: retry budget exhausted")


def _should_retry_gh(stderr: str) -> bool:
    return any(f"HTTP {code}" in stderr for code in _RETRYABLE_HTTP_CODES)


def _get(endpoint: str, **params):
    command = ["gh", "api", "--hostname", "github.com", "--method", "GET", endpoint]
    for key, value in params.items():
        command.extend(["--raw-field", f"{key}={value}"])
    for attempt in range(4):
        try:
            result = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=60)
        except FileNotFoundError:
            return _get_via_urllib(endpoint, **params)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"gh GET {endpoint}: {exc}") from exc
        if result.returncode == 0:
            try:
                return json.loads(result.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"gh GET {endpoint}: invalid JSON response") from exc
        stderr = result.stderr.strip()
        if any(marker in stderr.lower() for marker in _TLS_ERROR_MARKERS):
            # Snap-confined gh cannot read sandbox proxy certs in /tmp; Python urllib honors SSL_CERT_FILE.
            return _get_via_urllib(endpoint, **params)
        if _should_retry_gh(stderr) and attempt < 3:
            time.sleep(1.5 * (attempt + 1))
            continue
        raise RuntimeError(f"gh GET {endpoint}: {stderr or result.returncode}")
    raise RuntimeError(f"gh GET {endpoint}: retry budget exhausted")


def search(repo: str, topic: str, limit: int) -> tuple[list[int], bool]:
    """Return most recently updated matches across open, closed and merged PRs."""
    _check_repo(repo)
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")
    result = _get(
        "search/issues",
        q=f"repo:{repo} is:pr in:title,body,comments {topic}",
        sort="updated",
        order="desc",
        per_page=limit + 1,
    )
    items = result["items"]
    if result["incomplete_results"] or len(items) < min(result["total_count"], limit + 1):
        raise RuntimeError(f"Incomplete GitHub search for {repo}")
    if any(
        item["repository_url"].lower() != f"https://api.github.com/repos/{repo}".lower()
        or "pull_request" not in item
        for item in items
    ):
        raise RuntimeError(f"GitHub returned a result outside the requested PR scope in {repo}")
    return [item["number"] for item in items[:limit]], len(items) > limit


def _pages(endpoint: str, count: int):
    # Detect missing rows and updates that change the page size during collection.
    for offset in range(0, count, 100):
        rows = _get(endpoint, per_page=100, page=offset // 100 + 1)
        if len(rows) != min(100, count - offset):
            raise RuntimeError(f"GitHub returned an incomplete or changed collection at {endpoint}")
        yield from rows


def fetch(repo: str, number: int) -> dict:
    """Return the current PR body, changed paths and source-linked conversation comments."""
    _check_repo(repo)
    if number < 1:
        raise ValueError("PR number must be positive")
    path = f"repos/{repo}/pulls/{number}"
    pr = _get(path)
    if pr["changed_files"] > 3000:
        raise RuntimeError(f"{repo}#{number} exceeds the GitHub API limit of 3000 changed files")
    files = []
    for row in _pages(f"{path}/files", pr["changed_files"]):
        files.append(row["filename"])
        if "previous_filename" in row:
            files.append(row["previous_filename"])
    comments = [
        {
            "body": row["body"] or "",
            "author": (row["user"] or {}).get("login"),
            "url": row["html_url"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        for row in _pages(f"repos/{repo}/issues/{number}/comments", pr["comments"])
    ]
    # A push or retarget during pagination could otherwise attribute paths to the wrong SHA.
    current = _get(path)
    if (
        current["updated_at"] != pr["updated_at"]
        or current["head"]["sha"] != pr["head"]["sha"]
        or current["base"]["sha"] != pr["base"]["sha"]
    ):
        raise RuntimeError(f"{repo}#{number} changed during collection. Retry this PR.")
    return {
        "repo": repo,
        "number": number,
        "url": pr["html_url"],
        "title": pr["title"],
        "state": "merged" if pr["merged_at"] else pr["state"],
        "draft": pr["draft"],
        "base_ref": pr["base"]["ref"],
        "base_sha": pr["base"]["sha"],
        "head_sha": pr["head"]["sha"],
        "updated_at": pr["updated_at"],
        "body": pr["body"] or "",
        "files": list(dict.fromkeys(files)),
        "comments": sorted(comments, key=lambda comment: comment["created_at"]),
    }
