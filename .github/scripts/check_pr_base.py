#!/usr/bin/env python3
"""Allow main or the live head of an open parent PR in this repository."""

import os
import subprocess


def main() -> int:
    base = os.environ["GITHUB_BASE_REF"]
    if base == "main":
        return 0

    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["BASE_SHA"]
    comparison = subprocess.check_output(
        ["gh", "api", f"repos/{repo}/compare/main...{sha}", "--jq", ".status"],
        text=True,
    ).strip()
    if comparison in {"behind", "identical"}:
        reason = "base is already contained in main"
    elif comparison in {"ahead", "diverged"}:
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
            return 0
        reason = "no open parent PR matches this base branch and commit"
    else:
        raise ValueError(f"Unexpected GitHub comparison status: {comparison!r}")

    print(f"::error::{reason}. Retarget with gh pr edit {os.environ['PR_NUMBER']} --base main")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
