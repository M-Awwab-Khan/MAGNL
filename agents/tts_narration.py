"""
agents/tts_narration.py

1. Takes the scene plan's narration beats and rewrites them into
   a single flowing narration script timed to the video duration.
2. Sends the script to Deepgram TTS API and saves the audio file.

Runs Claude for the script writing (prose quality), then Deepgram for synthesis.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

from core.config import get_config
from core.llm import LLMTask, get_llm
from core.state import AgentState, JobStatus, NarrationResult
from utils.llm_content import normalize_response_content

_NARRATION_SYSTEM_PROMPT = """You are a mathematics educator writing narration for an animated video.
Write clear, engaging narration that matches the pacing of the animation.

Rules:
- Write in plain, spoken English — not academic prose.
- Explain each visual element as it appears.
- Keep sentences short and pauseable.
- Match the target duration: aim for roughly 130 words per minute of speaking time.
- Do NOT include stage directions, timestamps, or speaker labels.
- Output ONLY the narration text, nothing else.
"""

_NARRATION_PROMPT_TEMPLATE = """Write narration for a {duration:.0f}-second math animation.

Topic: {topic}
Title: {title}

The animation has these beats:
{beats}

Target word count: ~{word_count} words (at 130 words/minute for {duration:.0f}s).

Write the complete narration now:
"""

# Deepgram TTS model options
_DEEPGRAM_MODEL = "aura-asteria-en"  # Natural-sounding female voice


async def _synthesize_with_deepgram(
    text: str,
    output_path: Path,
    api_key: str,
) -> float:
    """
    Call Deepgram TTS API and save audio to output_path.
    Returns estimated duration in seconds.
    """
    url = "https://api.deepgram.com/v1/speak"
    params = {
        "model": _DEEPGRAM_MODEL,
        "encoding": "linear16",
        "container": "wav",
        "sample_rate": "24000",
    }

    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "application/json",
    }

    payload = {"text": text}

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(url, json=payload, params=params, headers=headers)
        response.raise_for_status()

        audio_bytes = response.content
        output_path.write_bytes(audio_bytes)

    # Estimate duration: WAV header is 44 bytes, then 16-bit samples at 24kHz
    # (bytes - 44) / (24000 * 2) = seconds
    audio_data_bytes = max(0, len(audio_bytes) - 44)
    estimated_duration = audio_data_bytes / (24000 * 2)
    return estimated_duration


def run_tts_narration(state: AgentState) -> AgentState:
    """LangGraph node: write narration script and synthesize audio."""
    start = time.time()
    state.status = JobStatus.NARRATING

    cfg = get_config()
    assert state.scene_plan is not None

    # Use actual video duration if available, otherwise scene plan hint
    duration = (
        state.execution_result.actual_duration_seconds
        if state.execution_result and state.execution_result.actual_duration_seconds
        else state.scene_plan.total_duration_hint_seconds
    )

    # ── Step 1: Write narration script with Claude ─────────────────────────
    llm, _ = get_llm(LLMTask.NARRATION, temperature=0.4)

    beats_text = "\n".join(
        f"Beat {b.index} ({b.duration_hint_seconds:.0f}s): {b.narration_beat}"
        for b in state.scene_plan.beats
    )

    target_words = int(duration / 60 * 130)

    prompt = _NARRATION_PROMPT_TEMPLATE.format(
        duration=duration,
        topic=state.scene_plan.topic,
        title=state.scene_plan.title,
        beats=beats_text,
        word_count=target_words,
    )

    messages = [
        SystemMessage(content=_NARRATION_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    response = llm.invoke(messages)
    script = normalize_response_content(response.content).strip()

    # ── Step 2: Synthesize with Deepgram ───────────────────────────────────
    audio_dir = cfg.manim_output_dir.resolve() / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / "narration.wav"

    audio_duration = asyncio.run(
        _synthesize_with_deepgram(script, audio_path, cfg.deepgram_api_key)
    )

    state.narration_result = NarrationResult(
        script=script,
        audio_path=str(audio_path),
        audio_duration_seconds=audio_duration,
    )

    state.timings["tts_narration"] = time.time() - start
    return state
