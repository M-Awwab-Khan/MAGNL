"""
core/state.py

Shared job state passed between all agents in the LangGraph pipeline.
This is the single source of truth for an entire animation generation job.
"""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    PENDING = "pending"
    UNDERSTANDING = "understanding"
    CODING = "coding"
    EXECUTING = "executing"
    NARRATING = "narrating"
    ALIGNING = "aligning"
    ASSEMBLING = "assembling"
    DONE = "done"
    FAILED = "failed"


class SceneBeat(BaseModel):
    """A single conceptual beat in the animation."""

    index: int
    concept: str
    objects: list[str]
    duration_hint_seconds: float
    narration_beat: str
    manim_hints: list[str] = Field(default_factory=list)


class ScenePlan(BaseModel):
    """Output of the Math Understanding Agent."""

    title: str
    topic: str
    total_duration_hint_seconds: float
    beats: list[SceneBeat]
    skill_files_needed: list[str] = Field(default_factory=list)
    example_files_needed: list[str] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    """Output of the Manim Sandbox Agent."""

    success: bool
    video_path: str | None = None
    actual_duration_seconds: float | None = None
    stdout: str = ""
    stderr: str = ""
    error_summary: str = ""


class NarrationResult(BaseModel):
    """Output of the TTS Narration Agent."""

    script: str
    audio_path: str | None = None
    audio_duration_seconds: float | None = None


class BeatAudio(BaseModel):
    """Per-beat narration audio metadata."""

    beat_index: int
    narration_text: str
    audio_path: str
    raw_duration_seconds: float
    target_duration_seconds: float
    atempo_factor: float = 1.0


class BeatManifest(BaseModel):
    """Manifest for all synthesized beat audio clips."""

    beats: list[BeatAudio]
    total_audio_duration_seconds: float


class RetryRecord(BaseModel):
    """One failed code generation attempt."""

    attempt: int
    code: str
    stderr: str
    error_summary: str


class AgentState(BaseModel):
    """
    The complete shared state for one animation generation job.
    Passed through every node in the LangGraph graph.
    """

    # ── Input ──────────────────────────────────────────────────────────────
    job_id: str
    user_prompt: str

    # ── Pipeline status ────────────────────────────────────────────────────
    status: JobStatus = JobStatus.PENDING
    error: str | None = None

    # ── Agent outputs ──────────────────────────────────────────────────────
    scene_plan: ScenePlan | None = None
    loaded_skills: dict[str, str] = Field(default_factory=dict)  # filename → content
    generated_code: str | None = None
    execution_result: ExecutionResult | None = None
    narration_result: NarrationResult | None = None
    beat_manifest: BeatManifest | None = None
    per_beat_durations: list[float] = Field(default_factory=list)
    final_video_path: str | None = None

    # ── Retry tracking ─────────────────────────────────────────────────────
    retry_count: int = 0
    retry_history: list[RetryRecord] = Field(default_factory=list)

    # ── Metadata ───────────────────────────────────────────────────────────
    selected_llm: str | None = None  # which model was chosen for each step
    timings: dict[str, float] = Field(default_factory=dict)

    class Config:
        use_enum_values = True
