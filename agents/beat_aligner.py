"""agents/beat_aligner.py

Computes final per-beat timing durations based on synthesized narration audio.
"""

from __future__ import annotations

import time

from core.state import AgentState, JobStatus


def run_beat_aligner(state: AgentState) -> AgentState:
    """LangGraph node: align beat durations between narration and visuals."""
    start = time.time()
    state.status = JobStatus.ALIGNING

    assert (
        state.scene_plan is not None
    ), "scene_plan must be set before beat_aligner runs"
    assert (
        state.beat_manifest is not None
    ), "beat_manifest must be set before beat_aligner runs"

    manifest = state.beat_manifest
    final_durations: list[float] = []

    for beat_audio in manifest.beats:
        raw = beat_audio.raw_duration_seconds
        hint = state.scene_plan.beats[beat_audio.beat_index].duration_hint_seconds

        ratio = raw / hint if hint > 0 else 1.0

        if ratio <= 1.0:
            beat_audio.target_duration_seconds = hint
            beat_audio.atempo_factor = 1.0
        elif ratio <= 1.25:
            beat_audio.atempo_factor = ratio
            beat_audio.target_duration_seconds = hint
        else:
            beat_audio.target_duration_seconds = raw
            beat_audio.atempo_factor = 1.0

        final_durations.append(beat_audio.target_duration_seconds)

    manifest.total_audio_duration_seconds = sum(final_durations)
    state.beat_manifest = manifest
    state.per_beat_durations = final_durations
    state.timings["beat_aligner"] = time.time() - start
    return state
