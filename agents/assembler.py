"""
agents/assembler.py

Builds a per-beat narration track and muxes it with rendered video.
"""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

from core.config import get_config
from core.state import AgentState, JobStatus


def _sanitize_filename(name: str) -> str:
    return re.sub(r"[^\w\-_]", "_", name).lower()


def _check_ffmpeg() -> bool:
    """Verify ffmpeg is available."""
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def _parse_beat_comment_durations(code: str) -> list[float]:
    """Parse # BEAT_i | X.XXs comments from generated code."""
    pattern = re.compile(r"#\s*BEAT_(\d+)\s*\|\s*([0-9]+(?:\.[0-9]+)?)s")
    matches = pattern.findall(code)
    if not matches:
        return []

    values: dict[int, float] = {}
    for idx, duration in matches:
        values[int(idx)] = float(duration)

    return [values[i] for i in sorted(values.keys())]


def _run_ffmpeg(cmd: list[str]) -> tuple[bool, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, proc.stderr


def _build_per_beat_audio(
    state: AgentState, work_dir: Path
) -> tuple[list[Path], str | None]:
    """Apply per-beat adjustments and return finalized beat audio files."""
    assert state.beat_manifest is not None

    final_paths: list[Path] = []
    for beat in state.beat_manifest.beats:
        src = Path(beat.audio_path)
        if not src.exists():
            return [], f"Missing beat audio file: {src}"

        current = src
        adjusted_path = work_dir / f"beat_{beat.beat_index}_adjusted.wav"
        padded_path = work_dir / f"beat_{beat.beat_index}_final.wav"

        if abs(beat.atempo_factor - 1.0) > 1e-6:
            ok, err = _run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(current),
                    "-filter:a",
                    f"atempo={beat.atempo_factor:.6f}",
                    str(adjusted_path),
                ]
            )
            if not ok:
                return [], f"Failed to atempo beat {beat.beat_index}: {err[-500:]}"
            current = adjusted_path

        adjusted_duration = beat.raw_duration_seconds / beat.atempo_factor
        pad_seconds = max(0.0, beat.target_duration_seconds - adjusted_duration)

        if pad_seconds > 1e-6:
            ok, err = _run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(current),
                    "-af",
                    f"apad=pad_dur={pad_seconds:.6f}",
                    "-t",
                    f"{beat.target_duration_seconds:.6f}",
                    str(padded_path),
                ]
            )
            if not ok:
                return [], f"Failed to pad beat {beat.beat_index}: {err[-500:]}"
            current = padded_path

        final_paths.append(current)

    return final_paths, None


def _concat_beats_to_track(
    beat_files: list[Path], output_path: Path
) -> tuple[bool, str]:
    """Concatenate beat WAV files into one final narration WAV."""
    input_args: list[str] = []
    for p in beat_files:
        input_args.extend(["-i", str(p)])

    labels = "".join(f"[{i}:a]" for i in range(len(beat_files)))
    filter_graph = f"{labels}concat=n={len(beat_files)}:v=0:a=1[a]"

    cmd = [
        "ffmpeg",
        "-y",
        *input_args,
        "-filter_complex",
        filter_graph,
        "-map",
        "[a]",
        str(output_path),
    ]
    return _run_ffmpeg(cmd)


def run_assembler(state: AgentState) -> AgentState:
    """LangGraph node: assemble per-beat narration and mux with video."""
    start = time.time()
    state.status = JobStatus.ASSEMBLING

    cfg = get_config()

    assert state.execution_result and state.execution_result.success
    assert state.execution_result.video_path
    assert state.narration_result
    assert state.beat_manifest is not None
    assert state.per_beat_durations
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

    output_dir = cfg.manim_output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_title = _sanitize_filename(state.scene_plan.title)
    final_path = output_dir / f"{safe_title}_final.mp4"
    work_dir = output_dir / "audio"
    work_dir.mkdir(parents=True, exist_ok=True)
    narration_final = work_dir / "narration_final.wav"

    # Invariant check: timings in generated code should match manifest totals.
    if state.generated_code:
        parsed_waits = _parse_beat_comment_durations(state.generated_code)
        if parsed_waits and len(parsed_waits) == len(state.per_beat_durations):
            parsed_sum = sum(parsed_waits)
            manifest_sum = sum(state.per_beat_durations)
            if abs(parsed_sum - manifest_sum) > 0.25:
                state.error = (
                    f"Timing mismatch detected before assembly: code waits={parsed_sum:.2f}s, "
                    f"manifest={manifest_sum:.2f}s"
                )

    beat_files, build_err = _build_per_beat_audio(state, work_dir)
    if build_err:
        state.status = JobStatus.FAILED
        state.error = build_err
        state.timings["assembler"] = time.time() - start
        return state

    ok_concat, concat_err = _concat_beats_to_track(beat_files, narration_final)
    if not ok_concat:
        state.status = JobStatus.FAILED
        state.error = f"Failed concatenating beat audio: {concat_err[-500:]}"
        state.timings["assembler"] = time.time() - start
        return state

    ok_mux, mux_err = _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-i",
            str(narration_final),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(final_path),
        ]
    )

    if ok_mux and final_path.exists():
        state.final_video_path = str(final_path)
        state.narration_result.audio_path = str(narration_final)
        state.narration_result.audio_duration_seconds = sum(state.per_beat_durations)
        state.status = JobStatus.DONE
    else:
        # Fallback: copy video without audio so at least we have something
        fallback_path = output_dir / f"{safe_title}_no_audio.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-c", "copy", str(fallback_path)],
            capture_output=True,
        )
        state.final_video_path = (
            str(fallback_path) if fallback_path.exists() else video_path
        )
        state.status = JobStatus.DONE
        state.error = (
            "Audio merge failed. "
            f"Saved video without audio to: {state.final_video_path}\n"
            f"FFmpeg stderr: {mux_err[-500:]}"
        )

    state.timings["assembler"] = time.time() - start
    return state
