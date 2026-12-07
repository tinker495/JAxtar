#!/usr/bin/env python3
"""Deterministic validator for JAxtar .agents/skills Markdown documents."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
TIMEOUT_CMD_RE = re.compile(
    r"(?:^|[;&|(\s`])timeout\s+((?:(?:--[A-Za-z0-9-]+(?:=\S+)?|-[ks]\s+\S+|-[A-Za-z])\s+)*)(\d+(?:\.\d+)?[smhd]?)\b"
)
SKIP_SCHEMES = ("http://", "https://", "mailto:", "file://", "conversation://", "sidecar://")


def _scrub_inline_code(line: str) -> str:
    """Replace matched backtick code spans with placeholder text without stripping link labels."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] != "`":
            out.append(line[i])
            i += 1
            continue
        j = i
        while j < n and line[j] == "`":
            j += 1
        ticks = line[i:j]
        search = j
        close_pos = -1
        while search < n:
            pos = line.find(ticks, search)
            if pos == -1:
                break
            before_ok = pos == j or line[pos - 1] != "`"
            after_ok = pos + len(ticks) == n or line[pos + len(ticks)] != "`"
            if before_ok and after_ok:
                close_pos = pos
                break
            search = pos + 1
        if close_pos == -1:
            out.append(ticks)
            i = j
        else:
            out.append("code")
            i = close_pos + len(ticks)
    return "".join(out)


def _strip_quotes(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1].strip()
    return value


def _check_frontmatter(skill_md: Path, lines: list[str], rel_display: str) -> list[str]:
    errors: list[str] = []
    if not lines or lines[0].strip() != "---":
        return [f"{rel_display}:1: missing opening YAML frontmatter delimiter '---'"]

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return [f"{rel_display}:1: unclosed YAML frontmatter delimiter '---'"]

    fields: dict[str, str] = {}
    for line_no, raw_line in enumerate(lines[1:end_idx], start=2):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line[0].isspace():
            continue
        if ":" not in raw_line:
            errors.append(f"{rel_display}:{line_no}: malformed frontmatter entry {raw_line!r}")
            continue
        key, value = raw_line.split(":", 1)
        fields[key.strip()] = _strip_quotes(value)

    expected_name = skill_md.parent.name
    actual_name = fields["name"] if "name" in fields else ""
    if not actual_name:
        errors.append(f"{rel_display}:1: frontmatter missing non-empty 'name'")
    elif actual_name != expected_name:
        errors.append(
            f"{rel_display}:1: frontmatter name {actual_name!r} does not match directory {expected_name!r}"
        )

    if "description" not in fields or not fields["description"]:
        errors.append(f"{rel_display}:1: frontmatter missing non-empty 'description'")

    if "disable-model-invocation" in fields and fields["disable-model-invocation"] not in {
        "true",
        "false",
    }:
        errors.append(
            f"{rel_display}:1: frontmatter 'disable-model-invocation' must be 'true' or 'false'"
        )
    return errors


def _check_markdown_body(md_path: Path, repo_root: Path, lines: list[str]) -> tuple[int, list[str]]:
    errors: list[str] = []
    links_checked = 0
    rel_display = md_path.relative_to(repo_root).as_posix()
    open_fence: tuple[str, int, int] | None = None

    for line_no, line in enumerate(lines, start=1):
        match = FENCE_RE.match(line)
        if match:
            marker, trailing = match.group(1), match.group(2).strip()
            ch, length = marker[0], len(marker)
            if open_fence is None:
                open_fence = (ch, length, line_no)
            else:
                open_ch, open_len, open_line = open_fence
                if ch == open_ch:
                    if not trailing and length >= open_len:
                        open_fence = None
                    elif trailing and length >= open_len:
                        errors.append(
                            f"{rel_display}:{line_no}: nested fence '{marker}{trailing}' collides "
                            f"with outer fence opened at line {open_line} (use more fence characters "
                            "on the outer fence)"
                        )
            continue

        for tmatch in TIMEOUT_CMD_RE.finditer(line):
            if "--foreground" not in tmatch.group(1).split():
                errors.append(
                    f"{rel_display}:{line_no}: bare 'timeout' without '--foreground' "
                    "(causes PTY SIGTTOU stops in agent shells; use 'timeout --foreground')"
                )

        if open_fence is not None:
            continue

        # Replace inline code with placeholder text so code-styled link labels like
        # [`references/doc.md`](references/doc.md) remain valid links while literal
        # `[x](y)` examples inside single- or multi-backtick spans are ignored.
        scrubbed = _scrub_inline_code(line)
        for link_match in LINK_RE.finditer(scrubbed):
            raw_target = link_match.group(1).strip()
            if not raw_target or raw_target.startswith("#"):
                continue
            target = raw_target.split()[0].strip("<>")
            if target.startswith(SKIP_SCHEMES) or target.startswith("#"):
                continue
            rel_part = target.split("#", 1)[0]
            if not rel_part:
                continue
            links_checked += 1
            resolved = (md_path.parent / rel_part).resolve()
            if not resolved.exists():
                errors.append(
                    f"{rel_display}:{line_no}: broken relative link {target!r} "
                    f"(resolved to {resolved})"
                )

    if open_fence is not None:
        _, _, open_line = open_fence
        errors.append(f"{rel_display}:{open_line}: unclosed fenced code block")

    return links_checked, errors


def check_skills(repo_root: Path) -> tuple[int, int, list[str]]:
    skills_root = repo_root / ".agents" / "skills"
    if not skills_root.is_dir():
        return 0, 0, []

    errors: list[str] = []
    checked_files = 0
    checked_links = 0

    for entry in sorted(skills_root.iterdir()):
        if not entry.is_dir():
            continue
        skill_md = entry / "SKILL.md"
        if not skill_md.is_file():
            errors.append(f"{entry.relative_to(repo_root).as_posix()}: missing SKILL.md")

    for md_path in sorted(skills_root.rglob("*.md")):
        checked_files += 1
        lines = md_path.read_text(encoding="utf-8").splitlines()
        rel_display = md_path.relative_to(repo_root).as_posix()
        if md_path.name == "SKILL.md" and md_path.parent.parent == skills_root:
            errors.extend(_check_frontmatter(md_path, lines, rel_display))
        link_count, body_errors = _check_markdown_body(md_path, repo_root, lines)
        checked_links += link_count
        errors.extend(body_errors)

    return checked_files, checked_links, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate .agents/skills Markdown files.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    repo_root = args.root.resolve()
    checked_files, checked_links, errors = check_skills(repo_root)
    print(
        f"Skill files checked: {checked_files}, "
        f"Relative links checked: {checked_links}, "
        f"Violations: {len(errors)}"
    )
    for err in errors:
        print(f"ERROR: {err}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
