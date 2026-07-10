"""
core/graph.py

Defines the LangGraph StateGraph that connects all agents.

Pipeline:
  math_understanding
       ↓
    skill_loader
            ↓
  tts_narration
      ↓
  beat_aligner
      ↓
  code_writer  ←──────────────────────────────┐
       ↓                                       │ retry (≤ MAX_RETRIES)
  sandbox_executor                             │
       ↓ (fail) ────────────────────────────── ┘
       ↓ (success)
  assembler
       ↓
  END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agents import (
    run_assembler,
    run_beat_aligner,
    run_code_writer,
    run_math_understanding,
    run_skill_loader,
    run_sandbox_executor,
    run_tts_narration,
)
from core.config import get_config
from core.state import AgentState, JobStatus


# ── Node wrappers (LangGraph nodes receive and return state dicts) ─────────


def _node_math_understanding(state: dict) -> dict:
    s = AgentState(**state)
    s = run_math_understanding(s)
    return s.model_dump()


def _node_code_writer(state: dict) -> dict:
    s = AgentState(**state)
    s = run_code_writer(s)
    return s.model_dump()


def _node_beat_aligner(state: dict) -> dict:
    s = AgentState(**state)
    s = run_beat_aligner(s)
    return s.model_dump()


def _node_skill_loader(state: dict) -> dict:
    s = AgentState(**state)
    s = run_skill_loader(s)
    return s.model_dump()


def _node_sandbox_executor(state: dict) -> dict:
    s = AgentState(**state)
    s = run_sandbox_executor(s)
    return s.model_dump()


def _node_tts_narration(state: dict) -> dict:
    s = AgentState(**state)
    s = run_tts_narration(s)
    return s.model_dump()


def _node_assembler(state: dict) -> dict:
    s = AgentState(**state)
    s = run_assembler(s)
    return s.model_dump()


# ── Routing logic ──────────────────────────────────────────────────────────


def _route_after_sandbox(state: dict) -> str:
    """
    After sandbox execution:
            - success → assembler
      - failure + retries remaining → code_writer (increment retry_count)
      - failure + no retries → END (failed)
    """
    cfg = get_config()
    s = AgentState(**state)

    if s.execution_result and s.execution_result.success:
        return "assembler"

    if s.retry_count < cfg.max_retries:
        return "retry_code_writer"

    return "fail"


def _node_increment_retry(state: dict) -> dict:
    """Increment retry counter before routing back to code_writer."""
    s = AgentState(**state)
    s.retry_count += 1
    return s.model_dump()


def _node_mark_failed(state: dict) -> dict:
    """Mark job as failed when all retries exhausted."""
    s = AgentState(**state)
    s.status = JobStatus.FAILED
    last = s.retry_history[-1] if s.retry_history else None
    s.error = f"Manim code generation failed after {s.retry_count} attempts.\n" + (
        f"Last error: {last.error_summary}" if last else ""
    )
    return s.model_dump()


# ── Build the graph ────────────────────────────────────────────────────────


def build_graph() -> StateGraph:
    """
    Construct and compile the LangGraph pipeline.
    Returns a compiled graph ready to invoke.
    """
    builder = StateGraph(dict)

    # ── Register nodes ─────────────────────────────────────────────────────
    builder.add_node("math_understanding", _node_math_understanding)
    builder.add_node("skill_loader", _node_skill_loader)
    builder.add_node("tts_narration", _node_tts_narration)
    builder.add_node("beat_aligner", _node_beat_aligner)
    builder.add_node("code_writer", _node_code_writer)
    builder.add_node("sandbox_executor", _node_sandbox_executor)
    builder.add_node("increment_retry", _node_increment_retry)
    builder.add_node("mark_failed", _node_mark_failed)
    builder.add_node("assembler", _node_assembler)

    # ── Edges ──────────────────────────────────────────────────────────────
    builder.add_edge(START, "math_understanding")
    builder.add_edge("math_understanding", "skill_loader")
    builder.add_edge("skill_loader", "tts_narration")
    builder.add_edge("tts_narration", "beat_aligner")
    builder.add_edge("beat_aligner", "code_writer")
    builder.add_edge("code_writer", "sandbox_executor")

    # Conditional routing after sandbox
    builder.add_conditional_edges(
        "sandbox_executor",
        _route_after_sandbox,
        {
            "assembler": "assembler",
            "retry_code_writer": "increment_retry",
            "fail": "mark_failed",
        },
    )

    # Retry loop: increment_retry → code_writer → sandbox_executor
    builder.add_edge("increment_retry", "code_writer")

    # Failure terminal
    builder.add_edge("mark_failed", END)

    # Success path
    builder.add_edge("assembler", END)

    return builder.compile()
