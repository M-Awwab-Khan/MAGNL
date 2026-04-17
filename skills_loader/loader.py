"""
skills_loader/loader.py

Utilities for discovering and loading skill files.
Selection is intentionally handled by an LLM agent (see agents/skill_loader.py),
not by keyword matching.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SkillFile:
    """Compact descriptor used by the LLM selector prompt."""

    path: str
    group: str
    size_bytes: int


def get_skill_root(
    skills_dir: Path, skill_pack: str = "manimce-best-practices"
) -> Path:
    """Resolve the root directory for a specific skill pack."""
    return skills_dir / skill_pack


def list_skill_files(skill_root: Path) -> list[SkillFile]:
    """List candidate skill files from a skill pack."""
    if not skill_root.exists():
        raise FileNotFoundError(
            f"Skill directory not found: {skill_root}\n"
            "Set SKILLS_DIR to a valid directory containing the skill packs."
        )

    files: list[SkillFile] = []

    direct_files = ["SKILL.md"]
    grouped_dirs = {
        "rules": "*.md",
        "templates": "*.py",
        "examples": "*.py",
        "references": "*.md",
    }

    for name in direct_files:
        p = skill_root / name
        if p.exists() and p.is_file():
            files.append(
                SkillFile(path=name, group="root", size_bytes=p.stat().st_size)
            )

    for group_name, pattern in grouped_dirs.items():
        group_dir = skill_root / group_name
        if not group_dir.exists():
            continue
        for p in sorted(group_dir.glob(pattern)):
            rel = p.relative_to(skill_root).as_posix()
            files.append(
                SkillFile(path=rel, group=group_name, size_bytes=p.stat().st_size)
            )

    return files


def load_selected_skill_files(
    skill_root: Path, selected_paths: list[str]
) -> dict[str, str]:
    """Load selected files from a skill pack and return {relative_path: content}."""
    loaded: dict[str, str] = {}

    skill_root_resolved = skill_root.resolve()

    for rel in selected_paths:
        candidate = (skill_root_resolved / rel).resolve()

        try:
            candidate.relative_to(skill_root_resolved)
        except ValueError:
            continue

        if not candidate.exists() or not candidate.is_file():
            continue

        key = candidate.relative_to(skill_root_resolved).as_posix()
        loaded[key] = candidate.read_text(encoding="utf-8")

    return loaded


def format_skills_for_prompt(skills: dict[str, str], max_chars: int = 40_000) -> str:
    """
    Format loaded skills into a prompt-ready string.
    Truncates to max_chars to avoid blowing the context window.
    """
    sections: list[str] = []
    total = 0

    # Prioritize: SKILL.md → templates → rules → examples
    priority_order = sorted(
        skills.keys(),
        key=lambda k: (
            0
            if k == "SKILL.md"
            else 1 if k.startswith("templates/") else 2 if k.startswith("rules/") else 3
        ),
    )

    for fname in priority_order:
        content = skills[fname]
        block = f"### {fname}\n```\n{content}\n```\n"
        if total + len(block) > max_chars:
            # Truncate this file
            remaining = (
                max_chars - total - len(f"### {fname}\n```\n...(truncated)\n```\n")
            )
            if remaining > 200:
                block = (
                    f"### {fname}\n```\n{content[:remaining]}\n...(truncated)\n```\n"
                )
            else:
                break
        sections.append(block)
        total += len(block)

    return "\n".join(sections)
