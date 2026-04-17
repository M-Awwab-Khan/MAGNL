"""
agents/assembler.py

Merges the rendered Manim video with the Deepgram TTS audio using FFmpeg.

Handles timing mismatches:
  - Audio shorter than video → pad with silence
  - Audio longer than video → speed-adjust audio (via atempo, max ±25%)
  - Too large a gap → freeze last frame to match audio length

Output: final MP4 at cfg.manim_output_dir / "{title}_final.mp4"
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

from core.config import get_config
from core.state import AgentState, JobStatus


def _sanitize_filename(name: str) -> str:
    return re.sub(r"[^\w\-_]", "_", name).lower()


def _get_video_duration(video_path: str) -> float:
    """Use ffprobe to get exact video duration."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def _check_ffmpeg() -> bool:
    """Verify ffmpeg is available."""
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def run_assembler(state: AgentState) -> AgentState:
    """LangGraph node: merge video + audio into final MP4."""
    start = time.time()
    state.status = JobStatus.ASSEMBLING

    cfg = get_config()

    assert state.execution_result and state.execution_result.success
    assert state.execution_result.video_path
    assert state.narration_result and state.narration_result.audio_path
    assert state.scene_plan

    if not _check_ffmpeg():
        state.status = JobStatus.FAILED
        state.error = (
            "ffmpeg not found. Install it with:\n"
            "  Ubuntu/Debian: sudo apt install ffmpeg\n"
            "  macOS:         brew install ffmpeg\n"
            "  Windows:       winget install ffmpeg"
        )
        return state

    video_path = state.execution_result.video_path
    audio_path = state.narration_result.audio_path

    # Get actual durations
    video_duration = _get_video_duration(video_path)
    audio_duration = state.narration_result.audio_duration_seconds or video_duration

    output_dir = cfg.manim_output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_title = _sanitize_filename(state.scene_plan.title)
    final_path = output_dir / f"{safe_title}_final.mp4"

    # ── Build FFmpeg command based on duration relationship ────────────────
    duration_ratio = audio_duration / video_duration if video_duration > 0 else 1.0

    if abs(duration_ratio - 1.0) < 0.05:
        # Within 5% — just mux directly
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(final_path),
        ]

    elif 0.75 <= duration_ratio <= 1.25:
        # Audio within ±25% of video → speed-adjust audio with atempo
        # atempo range: 0.5 to 2.0
        atempo = video_duration / audio_duration
        atempo = max(0.5, min(2.0, atempo))
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-filter:a", f"atempo={atempo:.4f}",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            str(final_path),
        ]

    elif audio_duration < video_duration:
        # Audio much shorter → pad with silence
        pad_duration = video_duration - audio_duration
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-filter_complex",
            f"[1:a]apad=pad_dur={pad_duration:.2f}[a]",
            "-map", "0:v",
            "-map", "[a]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(final_path),
        ]

    else:
        # Audio much longer → freeze last frame of video to match audio
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-filter_complex",
            f"[0:v]tpad=stop_mode=clone:stop_duration={audio_duration - video_duration:.2f}[v]",
            "-map", "[v]",
            "-map", "1:a",
            "-c:v", "libx264",
            "-c:a", "aac",
            "-b:a", "192k",
            str(final_path),
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True)

    if proc.returncode == 0 and final_path.exists():
        state.final_video_path = str(final_path)
        state.status = JobStatus.DONE
    else:
        # Fallback: copy video without audio so at least we have something
        fallback_path = output_dir / f"{safe_title}_no_audio.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-c", "copy", str(fallback_path)],
            capture_output=True,
        )
        state.final_video_path = str(fallback_path) if fallback_path.exists() else video_path
        state.status = JobStatus.DONE
        state.error = (
            f"Audio merge failed (ffmpeg exit {proc.returncode}). "
            f"Saved video without audio to: {state.final_video_path}\n"
            f"FFmpeg stderr: {proc.stderr[-500:]}"
        )

    state.timings["assembler"] = time.time() - start
    return state
