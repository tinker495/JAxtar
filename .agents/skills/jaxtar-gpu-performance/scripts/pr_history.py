"""Collect scoped optimization PR history for the JAxtar GPU skills."""

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from textwrap import shorten

from decision_sources import decision_sources
from github_history import MAX_LIMIT, fetch, search

REPOSITORIES = ("tinker495/JAxtar", "tinker495/PuXle", "tinker495/Xtructure")


def pr_ref(value: str) -> tuple[str, int]:
    repo, _, number = value.partition("#")
    if (
        repo not in REPOSITORIES
        or not number.isascii()
        or not number.isdecimal()
        or int(number) < 1
    ):
        raise argparse.ArgumentTypeError("expected a kernel-chain owner/repo#number")
    return repo, int(number)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", help="GitHub search terms for a subsystem or mechanism")
    parser.add_argument(
        "--repo",
        choices=REPOSITORIES,
        action="append",
        help="limit topic search to this repo (repeatable)",
    )
    parser.add_argument(
        "--limit", type=int, default=5, help=f"topic matches per repo (default 5, max {MAX_LIMIT})"
    )
    parser.add_argument(
        "--pr",
        type=pr_ref,
        action="append",
        default=[],
        help="include an exact owner/repo#number (repeatable)",
    )
    parser.add_argument(
        "--full-text",
        action="store_true",
        help="include the original PR bodies and conversation comments in the JSON",
    )
    args = parser.parse_args()
    if args.topic is not None and not args.topic.strip():
        parser.error("--topic requires search terms")
    if not (args.topic or args.pr):
        parser.error("supply --topic or --pr")
    if args.repo and not args.topic:
        parser.error("--repo scopes --topic searches")
    if not 1 <= args.limit <= MAX_LIMIT:
        parser.error(f"--limit must be between 1 and {MAX_LIMIT}")

    targets = set(args.pr)
    searches = {}
    errors = {}
    if args.topic:
        for repo in dict.fromkeys(args.repo or REPOSITORIES):
            try:
                numbers, capped = search(repo, args.topic, args.limit)
            except RuntimeError as error:
                errors[repo] = str(error)
                continue
            searches[repo] = {"numbers": numbers, "capped": capped}
            targets.update((repo, number) for number in numbers)

    records = []
    file_prs = defaultdict(list)
    for repo, number in sorted(targets):
        try:
            pr = fetch(repo, number)
        except RuntimeError as error:
            errors[f"{repo}#{number}"] = str(error)
            continue
        pr["decision_sources"] = decision_sources(pr)
        if not args.full_text:
            del pr["body"]
            for comment in pr["comments"]:
                comment["preview"] = shorten(comment.pop("body"), width=200, placeholder="…")
        records.append(pr)
        for path in pr["files"]:
            file_prs[f"{repo}:{path}"].append(number)

    report = {
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "topic": args.topic,
        "limit_per_repo": args.limit if args.topic else None,
        "requested_prs": [f"{repo}#{number}" for repo, number in sorted(set(args.pr))],
        "searches": searches,
        "pull_requests": records,
        "shared_files": {
            path: numbers for path, numbers in sorted(file_prs.items()) if len(numbers) > 1
        },
        "errors": errors,
    }
    json.dump(report, sys.stdout, indent=2, ensure_ascii=False)
    print()
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
