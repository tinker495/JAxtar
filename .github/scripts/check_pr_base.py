#!/usr/bin/env python3
"""Allow main or the live head of an open parent PR in this repository."""

from __future__ import annotations

import os
import subprocess
import time

DEFAULT_SETTLE_SECONDS = 15.0
DEFAULT_POLL_INTERVAL = 3.0


def _check_base(repo: str, base: str, sha: str) -> str | None:
    """Return None when ``(base, sha)`` is valid, or an error reason otherwise."""
    if base == "main":
        return None

    comparison = subprocess.check_output(
        ["gh", "api", f"repos/{repo}/compare/main...{sha}", "--jq", ".status"],
        text=True,
    ).strip()
    if comparison in {"behind", "identical"}:
        return "base is already contained in main"
    if comparison in {"ahead", "diverged"}:
        parents = subprocess.check_output(
            [
                "gh",
                "api",
                f"repos/{repo}/pulls",
                "--method",
                "GET",
                "--paginate",
                "-f",
                "state=open",
                "-f",
                f"head={repo.split('/')[0]}:{base}",
                "--jq",
                ".[].head | [.repo.full_name, .ref, .sha] | @tsv",
            ],
            text=True,
        )
        if f"{repo}\t{base}\t{sha}" in parents.splitlines():
            return None
        return "no open parent PR matches this base branch and commit"
    raise ValueError(f"Unexpected GitHub comparison status: {comparison!r}")


def _fetch_live_pr(repo: str, pr_number: str) -> tuple[str, str, str, str]:
    """Return ``(state, base_ref, base_sha, head_sha)`` for the live PR."""
    raw = subprocess.check_output(
        [
            "gh",
            "api",
            f"repos/{repo}/pulls/{pr_number}",
            "--jq",
            "[.state, .base.ref, .base.sha, .head.sha] | @tsv",
        ],
        text=True,
    ).strip()
    state, base_ref, base_sha, head_sha = raw.split("\t")
    return state, base_ref, base_sha, head_sha


def main() -> int:
    base = os.environ["BASE_REF"]
    if base == "main":
        return 0

    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["BASE_SHA"]
    pr_number = os.environ["PR_NUMBER"]
    reason = _check_base(repo, base, sha)
    if reason is None:
        return 0

    head_sha = os.environ.get("HEAD_SHA", "").strip()
    if head_sha:
        settle_seconds = max(
            0.0,
            float(os.environ.get("PR_BASE_SETTLE_SECONDS", str(DEFAULT_SETTLE_SECONDS))),
        )
        poll_interval = max(
            0.0,
            float(os.environ.get("PR_BASE_POLL_INTERVAL", str(DEFAULT_POLL_INTERVAL))),
        )
        poll_steps = int(settle_seconds // poll_interval) if poll_interval > 0 else 0
        for step in range(poll_steps + 1):
            if step > 0:
                time.sleep(poll_interval)
            live_state, live_base_ref, live_base_sha, live_head_sha = _fetch_live_pr(
                repo, pr_number
            )
            if live_state != "open":
                print(f"PR #{pr_number} is now {live_state}; skipping stale base check.")
                return 0
            if live_head_sha != head_sha:
                print(
                    f"PR #{pr_number} head advanced ({head_sha[:7]} -> {live_head_sha[:7]}); "
                    "this run is superseded."
                )
                return 0
            if step == 0 and live_base_ref == base and live_base_sha == sha:
                continue
            live_reason = _check_base(repo, live_base_ref, live_base_sha)
            if live_reason is None:
                print(f"PR #{pr_number} live base settled to {live_base_ref}@{live_base_sha[:7]}.")
                return 0
            reason = live_reason

    print(f"::error::{reason}. Retarget with gh pr edit {pr_number} --base main")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
