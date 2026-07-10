"""
agents/math_understanding.py

Decomposes the user's natural language prompt into a structured ScenePlan.
Runs on Claude (best at conceptual reasoning and mathematical understanding).

Output: ScenePlan with beats, duration hints, and skill file recommendations.
"""

from __future__ import annotations

import json
import time

from langchain_core.messages import HumanMessage, SystemMessage

from core.llm import LLMTask, get_llm
from core.state import AgentState, JobStatus, SceneBeat, ScenePlan
from utils.llm_content import normalize_response_content, remove_thinking_trace

_SYSTEM_PROMPT = """You are a mathematical animation director. Your job is to decompose a user's 
request for a math animation into a precise, structured scene plan that a Manim code writer can execute.

You must output ONLY valid JSON matching this exact schema — no markdown fences, no explanation:

{
  "title": "Short descriptive title",
  "topic": "The core mathematical topic",
  "total_duration_hint_seconds": <float>,
  "beats": [
    {
      "index": 0,
      "concept": "What this beat explains",
      "objects": ["list", "of", "manim", "objects", "needed"],
      "duration_hint_seconds": <float>,
      "narration_beat": "What the narrator should say during this beat (2-4 sentences)",
      "manim_hints": ["specific manim techniques or classes to use"]
    }
  ],
  "skill_files_needed": ["rules/latex.md", "rules/axes.md"],
  "example_files_needed": ["basic_animations.py", "graph_plotting.py"]
}

Rules:
- Break the topic into 3-6 distinct beats. Each beat is a self-contained visual moment.
- duration_hint_seconds per beat: 3-8 seconds. Total should be 20-60 seconds for v1.
- objects: use real Manim class names where possible (e.g. "MathTex", "Axes", "Circle", "Arrow").
- manim_hints: specific techniques like "use Write() for equations", "use Axes.plot() for curves".
- skill_files_needed: list rule files from manimce-best-practices/rules/ that are most relevant.
- example_files_needed: list example .py files from manimce-best-practices/examples/ that are most relevant.
- narration_beat: plain English, as if explaining to a curious student. No LaTeX in narration.
"""


def run_math_understanding(state: AgentState) -> AgentState:
    """LangGraph node: understand the math and produce a scene plan."""
    start = time.time()
    state.status = JobStatus.UNDERSTANDING

    llm, model_name = get_llm(LLMTask.MATH_UNDERSTANDING, temperature=0.3)
    state.selected_llm = model_name

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Create a scene plan for this animation request:\n\n{state.user_prompt}"
        ),
    ]

    response = llm.invoke(messages)
    raw = normalize_response_content(response.content).strip()

    # Strip markdown fences if the model added them anyway
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    print(f"Raw LLM response:\n{raw}\n")
    data = json.loads(raw)

    beats = [SceneBeat(**b) for b in data["beats"]]
    plan = ScenePlan(
        title=data["title"],
        topic=data["topic"],
        total_duration_hint_seconds=data["total_duration_hint_seconds"],
        beats=beats,
        skill_files_needed=data.get("skill_files_needed", []),
        example_files_needed=data.get("example_files_needed", []),
    )

    state.scene_plan = plan
    state.timings["math_understanding"] = time.time() - start
    return state
