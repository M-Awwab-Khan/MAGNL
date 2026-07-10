"""
main.py

Entry point for the Manim Multi-Agent Animation System.

Usage:
    python main.py "Explain the Pythagorean theorem visually"
    python main.py "Show how derivatives work using a tangent line on a curve"
    python main.py "Visualize Euler's identity e^(iπ) + 1 = 0"

Or import and call directly:
    from main import generate_animation
    result = generate_animation("Explain Fourier series")
    print(result.final_video_path)
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Callable

from core.config import get_config
from core.graph import build_graph
from core.state import AgentState, JobStatus
from utils.logger import (
    log_agent,
    log_beat_manifest,
    log_code,
    log_error,
    log_retry,
    log_scene_plan,
    log_start,
    log_success,
    console,
)


def _validate_required_config() -> None:
    cfg = get_config()
    missing = cfg.validate()
    if missing:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            f"Copy .env.example to .env and fill in your API keys."
        )


def generate_animation_with_progress(
    prompt: str,
    job_id: str,
    on_progress: Callable[[str, AgentState], None] | None = None,
) -> AgentState:
    """
    Run the full pipeline and emit progress per graph node.

    Args:
        prompt: Natural language description of the animation to generate.
        job_id: Job identifier.
        on_progress: Optional callback called after each node update.

    Returns:
        Final AgentState.
    """
    _validate_required_config()

    initial_state = AgentState(
        job_id=job_id,
        user_prompt=prompt,
    ).model_dump()

    graph = build_graph()
    final_state_dict = initial_state

    for event in graph.stream(initial_state, stream_mode="updates"):
        for node_name, state_update in event.items():
            final_state_dict = {**final_state_dict, **state_update}
            state = AgentState(**final_state_dict)
            if on_progress:
                on_progress(node_name, state)

    return AgentState(**final_state_dict)


def generate_animation(prompt: str, job_id: str | None = None) -> AgentState:
    """
    Run the full multi-agent pipeline for a given math animation prompt.

    Args:
        prompt: Natural language description of the animation to generate.
        job_id: Optional job identifier. Auto-generated if not provided.

    Returns:
        Final AgentState with .final_video_path set on success,
        or .status == JobStatus.FAILED with .error set on failure.
    """
    _validate_required_config()
    cfg = get_config()

    job_id = job_id or f"job_{uuid.uuid4().hex[:8]}"
    log_start(job_id, prompt)

    def _console_progress(node_name: str, state: AgentState) -> None:
        if node_name == "math_understanding" and state.scene_plan:
            log_agent("math_understanding", f"Plan: {state.scene_plan.title}")
            log_scene_plan(state.scene_plan)
        elif node_name == "skill_loader" and state.loaded_skills:
            log_agent("skill_loader", f"Loaded {len(state.loaded_skills)} skills")
        elif node_name == "tts_narration" and state.beat_manifest:
            log_agent(
                "tts_narration",
                f"Generated {len(state.beat_manifest.beats)} beat audio clips",
            )
        elif node_name == "beat_aligner" and state.beat_manifest:
            log_agent("beat_aligner", "Per-beat timing aligned")
            log_beat_manifest(state.beat_manifest)
        elif node_name == "code_writer" and state.generated_code:
            attempt = state.retry_count
            log_agent("code_writer", f"Attempt {attempt + 1}/{cfg.max_retries + 1}")
            log_code(state.generated_code, attempt + 1)
        elif node_name == "sandbox_executor" and state.execution_result:
            if state.execution_result.success:
                log_agent("sandbox_executor", "✓ Execution successful")
                console.print(f"  [green]Video:[/] {state.execution_result.video_path}")
            else:
                log_agent("sandbox_executor", "✗ Execution failed")
                log_retry(state.retry_count, state.execution_result.error_summary)
        elif node_name == "assembler":
            log_agent("assembler", "Merging video + audio")

    final = generate_animation_with_progress(prompt, job_id, on_progress=_console_progress)

    if final.status == JobStatus.DONE:
        log_success(final.final_video_path or "unknown", final.timings)
        if final.error:
            console.print(f"[yellow]Warning:[/] {final.error}")
    else:
        log_error(final.error or "Unknown failure")

    return final


# ── CLI entry point ────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        console.print(
            '[bold red]Usage:[/] python main.py [green]"Your animation prompt here"[/]'
        )
        console.print("\nExamples:")
        console.print('  python main.py "Explain the Pythagorean theorem"')
        console.print(
            '  python main.py "Visualize how integration finds area under a curve"'
        )
        console.print('  python main.py "Show Euler\'s identity step by step"')
        sys.exit(1)

    prompt = " ".join(sys.argv[1:])

    try:
        result = generate_animation(prompt)
        if result.status != JobStatus.DONE:
            sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]Fatal error:[/] {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
