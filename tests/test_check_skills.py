"""Skill Markdown validator specifications requested and approved by tinker495."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


def _load_check_skills_module() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "check_skills.py"
    spec = importlib.util.spec_from_file_location("jaxtar_check_skills", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Author: tinker495.
# Every tracked skill under JAxtar/.agents/skills/ must stay valid as skills evolve, and
# the validator must actually inspect live relative links rather than silently checking zero.
def test_check_skills_validates_live_repository_skills() -> None:
    mod = _load_check_skills_module()
    repo_root = Path(__file__).resolve().parents[1]
    checked_files, checked_links, errors = mod.check_skills(repo_root)
    assert checked_files >= 1
    assert checked_links >= 1
    assert errors == []


# Author: tinker495.
# Skill frontmatter must match its directory name and valid boolean flags, and outer code
# fences must not collide with nested equal-length fences (for example, ```bash inside
# ```markdown) while allowing wider outer fences such as four-backtick blocks.
def test_check_skills_rejects_invalid_frontmatter_and_nested_code_fences(tmp_path: Path) -> None:
    mod = _load_check_skills_module()
    skill_dir = tmp_path / ".agents" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)

    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: wrong-skill\n"
        "description: \n"
        "disable-model-invocation: maybe\n"
        "---\n\n"
        "```markdown\n"
        "```bash\n"
        "echo hi\n"
        "```\n"
        "```\n",
        encoding="utf-8",
    )
    checked_files, _checked_links, errors = mod.check_skills(tmp_path)
    assert checked_files == 1
    assert any("does not match directory" in err for err in errors)
    assert any("missing non-empty 'description'" in err for err in errors)
    assert any("disable-model-invocation" in err for err in errors)
    assert any("nested fence" in err for err in errors)

    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: demo-skill\n"
        "description: Valid demo skill.\n"
        "disable-model-invocation: true\n"
        "---\n\n"
        "````markdown\n"
        "```bash\n"
        "echo hi\n"
        "```\n"
        "````\n",
        encoding="utf-8",
    )
    checked_files, _checked_links, errors = mod.check_skills(tmp_path)
    assert checked_files == 1
    assert errors == []


# Author: tinker495.
# Code-styled link labels like [`references/doc.md`](references/doc.md) are the primary link
# format in JAxtar skills and must be validated, whereas literal link examples inside single-
# or multi-backtick inline code spans must be ignored without false positives.
def test_check_skills_validates_backtick_links_and_ignores_inline_code_spans(
    tmp_path: Path,
) -> None:
    mod = _load_check_skills_module()
    skill_dir = tmp_path / ".agents" / "skills" / "link-demo"
    refs_dir = skill_dir / "references"
    refs_dir.mkdir(parents=True)
    (refs_dir / "real.md").write_text("# Real reference\n", encoding="utf-8")

    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: link-demo\n"
        "description: Link validation test.\n"
        "---\n\n"
        "Valid backtick link: [`references/real.md`](references/real.md)\n"
        "Broken backtick link: [`references/missing.md`](references/missing.md)\n"
        "Single-backtick literal: `[example](nonexistent-single.md)`\n"
        "Multi-backtick literal: `` `[example](nonexistent-multi.md)` ``\n",
        encoding="utf-8",
    )
    checked_files, checked_links, errors = mod.check_skills(tmp_path)
    assert checked_files == 2
    assert checked_links == 2
    assert len(errors) == 1
    assert "references/missing.md" in errors[0]


# Author: tinker495.
# Running GNU timeout without --foreground inside a PTY agent shell detaches the child into
# a background process group and stalls pytest/TTY commands with SIGTTOU. Skill commands must
# therefore use timeout --foreground while plain English prose containing 'timeout' passes.
def test_check_skills_rejects_bare_timeout_without_foreground(tmp_path: Path) -> None:
    mod = _load_check_skills_module()
    skill_dir = tmp_path / ".agents" / "skills" / "timeout-demo"
    skill_dir.mkdir(parents=True)

    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: timeout-demo\n"
        "description: Timeout command validation test.\n"
        "---\n\n"
        "Use a timeout of 180 seconds in prose.\n\n"
        "```bash\n"
        "timeout 180 pytest tests\n"
        "timeout -k 2 30 python script.py\n"
        "timeout --foreground 180 pytest tests\n"
        "timeout -k 2 --foreground 30 python script.py\n"
        "```\n",
        encoding="utf-8",
    )
    _files, _links, errors = mod.check_skills(tmp_path)
    assert len(errors) == 2
    assert all("bare 'timeout' without '--foreground'" in err for err in errors)
