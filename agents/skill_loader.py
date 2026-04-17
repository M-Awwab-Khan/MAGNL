"""
agents/skill_loader.py

LLM-based skill loading agent.

Given a ScenePlan, the agent:
1. Enumerates available skill files from the configured skill pack.
2. Asks the LLM to select the most relevant subset.
3. Loads the selected files into state.loaded_skills for downstream code generation.
"""

from __future__ import annotations

import json
import time

from langchain_core.messages import HumanMessage, SystemMessage

from core.config import get_config
from core.llm import LLMTask, get_llm
from core.state import AgentState
from skills_loader import get_skill_root, list_skill_files, load_selected_skill_files
from utils.llm_content import normalize_response_content

_SYSTEM_PROMPT = """You are a retrieval planner for Manim coding skills.
Select the most relevant files for generating one animation scene.

Output ONLY valid JSON with this schema:
{
  "selected_files": ["SKILL.md", "rules/scenes.md"],
  "notes": "short reason"
}

Selection rules:
- Always include: SKILL.md, rules/scenes.md, rules/timing.md, templates/basic_scene.py when available.
- Include rules that match the required visual/math techniques.
- Include 2-5 examples maximum; prefer examples close to the scene plan.
- Keep total selection focused (usually 8-16 files).
- Never invent file paths. Choose only from the provided catalog.
"""


def _strip_json(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        payload = parts[1] if len(parts) > 1 else raw
        if payload.startswith("json"):
            payload = payload[4:]
        return payload.strip()
    return raw


def _fallback_selection(catalog_paths: set[str], state: AgentState) -> list[str]:
    selected: list[str] = []

    for base in [
        "SKILL.md",
        "rules/scenes.md",
        "rules/timing.md",
        "templates/basic_scene.py",
    ]:
        if base in catalog_paths:
            selected.append(base)

    if state.scene_plan:
        for requested in state.scene_plan.skill_files_needed:
            if requested in catalog_paths and requested not in selected:
                selected.append(requested)

        for requested in state.scene_plan.example_files_needed:
            prefixed = (
                requested
                if requested.startswith("examples/")
                else f"examples/{requested}"
            )
            if prefixed in catalog_paths and prefixed not in selected:
                selected.append(prefixed)

    return selected


def run_skill_loader(state: AgentState) -> AgentState:
    """LangGraph node: select and load skill files with an LLM."""
    start = time.time()
    cfg = get_config()

    assert (
        state.scene_plan is not None
    ), "scene_plan must be set before skill loader runs"

    skill_root = get_skill_root(cfg.skills_dir, "manimce-best-practices")
    catalog = list_skill_files(skill_root)
    catalog_paths = {entry.path for entry in catalog}

    llm, model_name = get_llm(LLMTask.SKILL_SELECTION, temperature=0.1)
    state.selected_llm = model_name

    beats_text = "\n".join(
        f"- Beat {b.index}: {b.concept} | objects={', '.join(b.objects)} | hints={', '.join(b.manim_hints)}"
        for b in state.scene_plan.beats
    )

    catalog_text = "\n".join(
        f"- {entry.path} (group={entry.group}, size={entry.size_bytes})"
        for entry in catalog
    )

    user_prompt = f"""Scene plan:
Title: {state.scene_plan.title}
Topic: {state.scene_plan.topic}
Duration: {state.scene_plan.total_duration_hint_seconds}s

Beats:
{beats_text}

Planner hints from previous step:
- skill_files_needed: {state.scene_plan.skill_files_needed}
- example_files_needed: {state.scene_plan.example_files_needed}

Skill catalog:
{catalog_text}
"""

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    selected_files: list[str]

    try:
        response = llm.invoke(messages)
        payload = normalize_response_content(response.content)
        data = json.loads(_strip_json(payload))
        proposed = data.get("selected_files", [])
        selected_files = [p for p in proposed if p in catalog_paths]
    except Exception:
        selected_files = []

    if not selected_files:
        selected_files = _fallback_selection(catalog_paths, state)

    state.loaded_skills = load_selected_skill_files(skill_root, selected_files)
    state.timings["skill_loader"] = time.time() - start
    return state
