"""
agents/code_writer.py

Generates Manim (ManimCE) Python code from the scene plan.
Runs on GPT-4o (strong at Python code generation).

On first call: generates fresh code from the scene plan + loaded skills.
On retry calls: receives previous code + stderr and rewrites to fix errors.
"""

from __future__ import annotations

import ast
import re
import time

from langchain_core.messages import HumanMessage, SystemMessage

from core.llm import LLMTask, get_llm
from core.state import AgentState, JobStatus, RetryRecord
from skills_loader import format_skills_for_prompt
from utils.llm_content import normalize_response_content

_SYSTEM_PROMPT = """You are an expert Manim (ManimCE) Python developer. You write clean, 
correct, runnable Manim scenes. You follow the skill guides provided exactly.

Rules you must NEVER break:
1. Output ONLY the Python code — no markdown fences, no explanation text, no comments outside the code.
2. The file must be self-contained and runnable with: manim -q{quality} scene.py {class_name}
3. Use ONE Scene class named exactly: GeneratedScene
4. Use self.wait() between beats with the exact durations from the scene plan.
5. Always include timing comments: # BEAT 0 | 5.0s  so the assembler can parse timings.
6. LaTeX strings must use raw strings: r"\\frac{{a}}{{b}}" syntax.
7. Import only from manim — no external dependencies beyond standard library.
8. Handle all positioning explicitly — never rely on default placement for multiple objects.
9. At the very end of construct(), add a final self.wait(1) for clean ending.
10. Make the animation visually interesting: use colors, smooth transitions, and clear layout.

Available Manim quality flags for reference: low_quality (-ql), medium_quality (-qm), high_quality (-qh)
"""

_INITIAL_PROMPT_TEMPLATE = """Generate a complete Manim scene for this plan:

## Scene Plan
Title: {title}
Topic: {topic}
Total duration hint: {total_duration}s

### Beats
{beats}

## Skill Reference (follow these exactly)
{skills}

Generate the complete Python file now. Remember: GeneratedScene class, output only code.
"""

_RETRY_PROMPT_TEMPLATE = """The previous Manim code failed to execute. Fix ALL errors.

## Original Scene Plan
Title: {title}
Topic: {topic}

## Failed Code (attempt {attempt})
```python
{failed_code}
```

## Error Output
```
{stderr}
```

## Error Summary
{error_summary}

## Skill Reference
{skills}

## Previous attempts that also failed:
{prior_attempts}

Rewrite the COMPLETE file from scratch, fixing all errors. Output ONLY Python code.
"""


def _format_beats(plan) -> str:
    lines = []
    for beat in plan.beats:
        lines.append(
            f"Beat {beat.index}: {beat.concept}\n"
            f"  Objects: {', '.join(beat.objects)}\n"
            f"  Duration: {beat.duration_hint_seconds}s\n"
            f"  Narration: {beat.narration_beat}\n"
            f"  Manim hints: {', '.join(beat.manim_hints)}"
        )
    return "\n\n".join(lines)


def _extract_code(raw: str) -> str:
    """Strip any accidental markdown fences the LLM adds."""
    raw = raw.strip()
    if raw.startswith("```"):
        # Find first ``` and last ```
        parts = raw.split("```")
        # parts[1] is the content between first pair of fences
        code = parts[1]
        if code.startswith("python"):
            code = code[6:]
        return code.strip()
    return raw


def _is_complete_scene_code(code: str, expected_beats: int) -> bool:
    """Heuristic completeness check to catch truncated generations."""
    if "class GeneratedScene(Scene):" not in code:
        return False

    if "self.wait(1)" not in code:
        return False

    beat_markers = re.findall(r"#\s*BEAT\s+\d+\s*\|", code)
    if len(beat_markers) < expected_beats:
        return False

    try:
        ast.parse(code)
    except SyntaxError:
        return False

    return True


def run_code_writer(state: AgentState) -> AgentState:
    """LangGraph node: write (or rewrite) Manim code."""
    start = time.time()
    state.status = JobStatus.CODING

    assert (
        state.scene_plan is not None
    ), "scene_plan must be set before code writer runs"

    llm, model_name = get_llm(
        LLMTask.CODE_DEBUG if state.retry_count > 0 else LLMTask.CODE_GENERATION,
        temperature=0.1,
    )
    state.selected_llm = model_name

    if not state.loaded_skills:
        raise RuntimeError(
            "No skills loaded in state. Ensure run_skill_loader executes before code_writer."
        )

    skills_text = format_skills_for_prompt(state.loaded_skills)

    if state.retry_count == 0:
        # ── First attempt ─────────────────────────────────────────────────
        prompt = _INITIAL_PROMPT_TEMPLATE.format(
            title=state.scene_plan.title,
            topic=state.scene_plan.topic,
            total_duration=state.scene_plan.total_duration_hint_seconds,
            beats=_format_beats(state.scene_plan),
            skills=skills_text,
        )
    else:
        # ── Retry: include full error context ─────────────────────────────
        prior = ""
        for rec in state.retry_history[:-1]:  # all but the most recent
            prior += f"Attempt {rec.attempt}: {rec.error_summary}\n"

        last = state.retry_history[-1]
        prompt = _RETRY_PROMPT_TEMPLATE.format(
            title=state.scene_plan.title,
            topic=state.scene_plan.topic,
            attempt=last.attempt,
            failed_code=last.code,
            stderr=last.stderr[-3000:],  # last 3000 chars to stay in context
            error_summary=last.error_summary,
            skills=skills_text,
            prior_attempts=prior or "None",
        )

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    response = llm.invoke(messages)
    code = _extract_code(normalize_response_content(response.content))

    # Some providers may stream segmented content or stop early on long outputs.
    # If we detect incomplete code, regenerate once with an explicit full-file instruction.
    if not _is_complete_scene_code(code, expected_beats=len(state.scene_plan.beats)):
        repair_messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"{prompt}\n\n"
                    "Your previous answer was incomplete or truncated. "
                    "Regenerate the COMPLETE file from imports through the end of construct(). "
                    "Include every beat and finish with self.wait(1). "
                    "Output ONLY Python code."
                )
            ),
        ]
        repair_response = llm.invoke(repair_messages)
        repaired_code = _extract_code(
            normalize_response_content(repair_response.content)
        )
        if _is_complete_scene_code(
            repaired_code, expected_beats=len(state.scene_plan.beats)
        ):
            code = repaired_code

    state.generated_code = code
    state.timings[f"code_writer_attempt_{state.retry_count}"] = time.time() - start
    return state
