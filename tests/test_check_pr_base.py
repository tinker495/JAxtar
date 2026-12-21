"""Regression tests for stacked PR base checking and CI workflow contracts.

Author: tinker495.
Added to prevent false-positive Check stacked PR base failures caused by
GitHub Native Stack cascade retarget races (7-8s window after parent merge),
multi-branch git push webhook BASE_SHA snapshots, and duplicate pr-base.yml runs,
while keeping genuine stale-parent blocking intact.
"""

from __future__ import annotations

import runpy
import subprocess
import time
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / ".github/scripts/check_pr_base.py"


def _run_guard(
    monkeypatch: pytest.MonkeyPatch,
    github_handler,
    *,
    base_ref: str = "stack/parent",
    base_sha: str = "old_parent",
    head_sha: str | None = "child_head",
    settle_seconds: str = "6",
    poll_interval: str = "3",
) -> int:
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/project")
    monkeypatch.setenv("BASE_REF", base_ref)
    monkeypatch.setenv("BASE_SHA", base_sha)
    monkeypatch.setenv("PR_NUMBER", "17")
    monkeypatch.setenv("PR_BASE_SETTLE_SECONDS", settle_seconds)
    monkeypatch.setenv("PR_BASE_POLL_INTERVAL", poll_interval)
    if head_sha is None:
        monkeypatch.delenv("HEAD_SHA", raising=False)
    else:
        monkeypatch.setenv("HEAD_SHA", head_sha)
    monkeypatch.setattr(subprocess, "check_output", github_handler)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    module = runpy.run_path(str(SCRIPT_PATH))
    return int(module["main"]())


# Author: tinker495.
# Verify that a cascade retarget to main during the settle window exits 0 instead
# of failing spuriously while GitHub Native Stack is still moving the child PR.
def test_check_pr_base_handles_cascade_retarget_to_main(monkeypatch: pytest.MonkeyPatch) -> None:
    live_polls = 0

    def github(args, *, text):
        nonlocal live_polls
        assert args[:2] == ["gh", "api"] and text
        if "compare/main...old_parent" in args[2]:
            return "behind"
        if args[2] == "repos/owner/project/pulls/17":
            live_polls += 1
            if live_polls == 1:
                return "open\tstack/parent\told_parent\tchild_head\n"
            return "open\tmain\tmain_tip\tchild_head\n"
        raise AssertionError(f"Unexpected gh api call: {args}")

    assert _run_guard(monkeypatch, github) == 0
    assert live_polls == 2


# Author: tinker495.
# Verify that a run whose HEAD_SHA was already superseded by a stack rebase exits 0
# rather than emailing a failure for an obsolete commit.
def test_check_pr_base_handles_superseded_head_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    def github(args, *, text):
        assert args[:2] == ["gh", "api"] and text
        if "compare/main...old_parent" in args[2]:
            return "behind"
        if args[2] == "repos/owner/project/pulls/17":
            return "open\tstack/parent\told_parent\trebased_child_head\n"
        raise AssertionError(f"Unexpected gh api call: {args}")

    assert _run_guard(monkeypatch, github) == 0


# Author: tinker495.
# Verify that an already closed/merged PR does not emit a stale-base failure.
def test_check_pr_base_handles_closed_pr(monkeypatch: pytest.MonkeyPatch) -> None:
    def github(args, *, text):
        assert args[:2] == ["gh", "api"] and text
        if "compare/main...old_parent" in args[2]:
            return "behind"
        if args[2] == "repos/owner/project/pulls/17":
            return "closed\tstack/parent\told_parent\tchild_head\n"
        raise AssertionError(f"Unexpected gh api call: {args}")

    assert _run_guard(monkeypatch, github) == 0


# Author: tinker495.
# Verify that a multi-branch git push whose webhook captured a stale BASE_SHA passes
# once the live PR base SHA matches the live open parent PR head.
def test_check_pr_base_handles_multibranch_push_stale_base_sha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def github(args, *, text):
        assert args[:2] == ["gh", "api"] and text
        if "compare/main...old_parent" in args[2]:
            return "ahead"
        if "compare/main...new_parent" in args[2]:
            return "ahead"
        if args[2] == "repos/owner/project/pulls":
            return "owner/project\tstack/parent\tnew_parent\n"
        if args[2] == "repos/owner/project/pulls/17":
            return "open\tstack/parent\tnew_parent\tchild_head\n"
        raise AssertionError(f"Unexpected gh api call: {args}")

    assert _run_guard(monkeypatch, github) == 0


# Author: tinker495.
# Verify that a genuinely stale stacked PR (still open on the same HEAD_SHA targeting
# a merged/closed parent after settle expires) still fails with exit code 1.
def test_check_pr_base_still_blocks_persistent_stale_parent(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    live_polls = 0

    def github(args, *, text):
        nonlocal live_polls
        assert args[:2] == ["gh", "api"] and text
        if "compare/main...old_parent" in args[2]:
            return "behind"
        if args[2] == "repos/owner/project/pulls/17":
            live_polls += 1
            return "open\tstack/parent\told_parent\tchild_head\n"
        raise AssertionError(f"Unexpected gh api call: {args}")

    assert _run_guard(monkeypatch, github, settle_seconds="6", poll_interval="3") == 1
    assert live_polls == 3
    assert "gh pr edit 17 --base main" in capsys.readouterr().out


# Author: tinker495.
# Verify backward compatibility when HEAD_SHA is unset (offline guard callers):
# fail immediately without polling the live PR endpoint.
def test_check_pr_base_without_head_sha_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def github(args, *, text):
        assert args[:2] == ["gh", "api"] and text
        if "compare/main...old_parent" in args[2]:
            return "behind"
        raise AssertionError(f"Unexpected live PR call without HEAD_SHA: {args}")

    assert _run_guard(monkeypatch, github, head_sha=None) == 1
    assert "gh pr edit 17 --base main" in capsys.readouterr().out


# Author: tinker495.
# Verify pr-base.yml is removed (avoiding duplicate race-prone emails), ci.yml places
# Check stacked PR base last in lint with HEAD_SHA, and workflows use Node-24 actions.
def test_ci_workflow_contracts_for_stacked_pr_base() -> None:
    workflows = REPO_ROOT / ".github/workflows"
    assert not (workflows / "pr-base.yml").exists()

    ci = yaml.load((workflows / "ci.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert "edited" in ci["on"]["pull_request"]["types"]
    lint_steps = ci["jobs"]["lint"]["steps"]
    last_step = lint_steps[-1]
    assert "check_pr_base.py" in last_step["run"]
    assert last_step["env"]["BASE_REF"] == "${{ github.event.pull_request.base.ref }}"
    assert last_step["env"]["BASE_SHA"] == "${{ github.event.pull_request.base.sha }}"
    assert last_step["env"]["HEAD_SHA"] == "${{ github.event.pull_request.head.sha }}"

    for wf_name in ("ci.yml", "slow-tests.yml", "docs.yml"):
        wf_path = workflows / wf_name
        if not wf_path.exists():
            continue
        text = wf_path.read_text(encoding="utf-8")
        assert "actions/checkout@v4" not in text, f"{wf_name} still uses actions/checkout@v4"
        assert "astral-sh/setup-uv@v6" not in text, f"{wf_name} still uses astral-sh/setup-uv@v6"
