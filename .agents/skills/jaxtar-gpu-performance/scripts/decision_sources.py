"""Locate explicit triage decisions in the performance skills' published PR formats."""

import re
from collections.abc import Iterator

_VALUE = r"(?P<decision>KEEP|HOLD|CLOSE)\b(?: / Ready for Review| \([^()]*\)|\s+[—–]\s+.+)?"
_LABEL = r"(?:판정|(?:hardware |triage )?verdict)(?:\s*[:：]\s*|\s+)"
_SUMMARY_LABEL = re.compile(r"^(?:- )?" + _LABEL + _VALUE + r"[.!]?$", re.I)
# Rewritten bodies place the decision beside the SHA of the tested candidate.
_TESTED_DECISION = re.compile(r"검증 SHA `[0-9a-f]{7,40}`,\s*판정\s+" + _VALUE + r"\)?[.!]?$", re.I)
_COMMENT_HEADING = re.compile(
    r"^#{1,6}\s+(?:GPU 성능 트리아지 판정|(?:실제 CUDA 하드웨어|GPU) 실측 검증 결과|"
    r"범위 재검토 결과|(?:hardware |triage )?verdict)\s*[:：—–-]\s*" + _VALUE + r"$",
    re.I,
)
_PR_REFERENCE = re.compile(r"#\d+|/pull/\d+")
_CONDITIONAL = re.compile(
    r"\b(?:if|unless|would|pending|example|template)\b|가정|예시|경우|조건부", re.I
)
_MEASUREMENT = re.compile(
    r"^(?:RTX \d+[^#]*? 기준 실측 검토 결과, |[\w.-]+/[\w.-]+#\d+ 연결 실측 결과, \*\*RTX \d+ )"
)
_COMPARATOR = re.compile(r"`#\d+` 적용 스택|부모 브랜치\(`#\d+`\) 대비")


def _prose(markdown: str) -> Iterator[str]:
    """Skip quoted, hidden and code examples before considering any statement."""
    markdown = re.sub(
        r"<!--.*?(?:-->|\Z)|<(pre|blockquote)\b[^>]*>.*?(?:</\1>|\Z)",
        "\x00",
        markdown,
        flags=re.S | re.I,
    )
    fence = ""
    for line in markdown.splitlines():
        if marker := re.match(r" {0,3}(`{3,}|~{3,})(.*)$", line):
            ticks, tail = marker.groups()
            if not fence:
                fence = ticks
            elif ticks.startswith(fence) and not tail.strip():
                fence = ""
            continue
        if fence or "\x00" in line or line.startswith(("    ", "\t")):
            continue
        stripped = line.strip()
        if stripped and not stripped.startswith(">"):
            yield stripped


def _comment_decision(line: str) -> str | None:
    if _CONDITIONAL.search(line):
        return None
    heading = _COMMENT_HEADING.fullmatch(line.replace("**", ""))
    if heading and not _PR_REFERENCE.search(line):
        return heading["decision"].upper()

    # Early measurement reports name the comparison stack or linked study in the opening.
    # Accept only known comparator positions; another numbered PR may be the decision target.
    opening = _MEASUREMENT.match(line)
    if not opening or _PR_REFERENCE.search(_COMPARATOR.sub("", line[opening.end() :])):
        return None
    if line.endswith("**유지(KEEP)**로 분류합니다."):
        return "KEEP"
    if line.endswith(
        (
            "**종료(CLOSE)** 합니다.",
            "되어 PR을 종료(close)합니다.**",
            "없어 PR을 종료(close)합니다.**",
        )
    ):
        return "CLOSE"
    return None


def decision_sources(pr: dict) -> list[dict]:
    """Return source statements, preserving multiple decisions and their provenance."""
    sources = []
    lines = _prose(pr["body"])
    if next(lines, "").casefold() == "## summary":
        for line in lines:
            # Beyond this point a bare label can describe a prior PR or a proposed experiment.
            if line.startswith("#") or _PR_REFERENCE.search(line) or _CONDITIONAL.search(line):
                break
            plain = line.replace("**", "")
            match = _SUMMARY_LABEL.fullmatch(plain) or _TESTED_DECISION.search(plain)
            if match:
                sources.append(
                    {
                        "kind": "body",
                        "decision": match["decision"].upper(),
                        "quote": line,
                        "url": pr["url"],
                    }
                )

    for comment in pr["comments"]:
        opening = next(_prose(comment["body"]), "")
        if decision := _comment_decision(opening):
            sources.append(
                {
                    "kind": "comment",
                    "decision": decision,
                    "quote": opening,
                    "url": comment["url"],
                    "created_at": comment["created_at"],
                    "updated_at": comment["updated_at"],
                }
            )
    return sources
