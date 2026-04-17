"""
agents/tts_narration.py

Generates per-beat narration and synthesizes one WAV file per beat.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

from core.config import get_config
from core.llm import LLMTask, get_llm
from core.state import AgentState, BeatAudio, BeatManifest, JobStatus, NarrationResult
from utils.llm_content import normalize_response_content

_NARRATION_SYSTEM_PROMPT = """You are writing per-beat narration for a math animation.
Output ONLY valid JSON - no fences, no explanation:

{
    "beats": [
        {
            "beat_index": 0,
            "narration": "The narration text for this beat only"
        }
    ]
}

Rules:
- Each beat's narration must fit within duration_hint_seconds * 1.1 at 130wpm.
- 130wpm is about 2.17 words/second. Keep each beat concise.
- Write in plain spoken English, present tense, describing what is on screen.
- No stage directions, no "(pause)", no LaTeX notation.
- Each beat must be self-contained.
"""

# Deepgram TTS model options
_DEEPGRAM_MODEL = "aura-2-thalia-en"  # Natural-sounding female voice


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
        "speed": "0.8",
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

    return _wav_duration_seconds(output_path)


def _wav_duration_seconds(path: Path) -> float:
    """Estimate WAV duration for 16-bit, 24kHz mono PCM."""
    size_bytes = path.stat().st_size
    audio_data_bytes = max(0, size_bytes - 44)
    return audio_data_bytes / (24000 * 2)


def _strip_json_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        payload = parts[1] if len(parts) > 1 else raw
        if payload.startswith("json"):
            payload = payload[4:]
        return payload.strip()
    return raw


async def _synthesize_all_beats(
    beat_entries: list[tuple[int, str]],
    audio_dir: Path,
    api_key: str,
) -> list[tuple[int, str, float]]:
    """Synthesize each beat narration concurrently."""
    tasks = []
    paths: list[Path] = []

    for beat_index, text in beat_entries:
        beat_path = audio_dir / f"beat_{beat_index}.wav"
        paths.append(beat_path)
        tasks.append(_synthesize_with_deepgram(text, beat_path, api_key))

    durations = await asyncio.gather(*tasks)
    return [
        (beat_index, str(paths[i]), durations[i])
        for i, (beat_index, _) in enumerate(beat_entries)
    ]


def run_tts_narration(state: AgentState) -> AgentState:
    """LangGraph node: write per-beat narration and synthesize beat WAVs."""
    start = time.time()
    state.status = JobStatus.NARRATING

    cfg = get_config()
    assert state.scene_plan is not None

    llm, _ = get_llm(LLMTask.NARRATION, temperature=0.4)

    beats_lines: list[str] = []
    for b in state.scene_plan.beats:
        budget_seconds = b.duration_hint_seconds * 1.1
        word_budget = int(budget_seconds * 2.17)
        beats_lines.append(
            (
                f"- beat_index={b.index} | concept={b.concept} | "
                f"duration_hint_seconds={b.duration_hint_seconds:.2f} | "
                f"duration_with_buffer={budget_seconds:.2f}s | "
                f"target_max_words={word_budget} | "
                f"guidance={b.narration_beat}"
            )
        )
    beats_text = "\n".join(beats_lines)

    prompt = (
        "Beats to narrate:\n"
        f"{beats_text}\n\n"
        "Return JSON for every beat index exactly once."
    )

    messages = [
        SystemMessage(content=_NARRATION_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    response = llm.invoke(messages)
    payload = _strip_json_fences(normalize_response_content(response.content))
    data = json.loads(payload)

    beats_json = data.get("beats", [])
    narration_by_index: dict[int, str] = {}
    for item in beats_json:
        idx = int(item["beat_index"])
        narration = str(item.get("narration", "")).strip()
        if narration:
            narration_by_index[idx] = narration

    # Fallback for missing beats to keep pipeline robust.
    for b in state.scene_plan.beats:
        narration_by_index.setdefault(b.index, b.narration_beat)

    script = "\n".join(narration_by_index[b.index] for b in state.scene_plan.beats)

    audio_dir = cfg.manim_output_dir.resolve() / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    ordered_entries = [
        (b.index, narration_by_index[b.index]) for b in state.scene_plan.beats
    ]
    synthesized = asyncio.run(
        _synthesize_all_beats(ordered_entries, audio_dir, cfg.deepgram_api_key)
    )

    beat_audio_items: list[BeatAudio] = []
    for beat_index, audio_path, raw_duration in synthesized:
        beat_audio_items.append(
            BeatAudio(
                beat_index=beat_index,
                narration_text=narration_by_index[beat_index],
                audio_path=audio_path,
                raw_duration_seconds=raw_duration,
                target_duration_seconds=raw_duration,
                atempo_factor=1.0,
            )
        )

    beat_audio_items.sort(key=lambda x: x.beat_index)
    total_audio_duration = sum(b.raw_duration_seconds for b in beat_audio_items)

    state.beat_manifest = BeatManifest(
        beats=beat_audio_items,
        total_audio_duration_seconds=total_audio_duration,
    )
    state.per_beat_durations = [b.raw_duration_seconds for b in beat_audio_items]

    state.narration_result = NarrationResult(
        script=script,
        audio_path=None,
        audio_duration_seconds=total_audio_duration,
    )

    state.timings["tts_narration"] = time.time() - start
    return state
