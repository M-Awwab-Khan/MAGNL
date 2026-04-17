"""
agents/sandbox_executor.py

Executes the generated Manim code in a subprocess.
Captures stdout/stderr, detects the output video path, and
records duration metadata.

On failure, writes to state.retry_history so the code writer
can learn from the error on the next attempt.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from core.config import get_config
from core.state import AgentState, ExecutionResult, JobStatus, RetryRecord

# Manim quality flag mapping
_QUALITY_FLAGS = {
    "low_quality": "-ql",
    "medium_quality": "-qm",
    "high_quality": "-qh",
}

# Pattern Manim prints when it finishes rendering
_FILE_READY_PATTERN = re.compile(r"File ready at '(.+?)'")
_DURATION_PATTERN = re.compile(r"Animation (\d+) : .*?(\d+\.?\d*) s")


def _summarize_error(stderr: str, stdout: str) -> str:
    """Extract the most useful error lines from Manim's stderr."""
    lines = (stderr + "\n" + stdout).splitlines()
    error_lines = []
    capture = False
    for line in lines:
        if any(kw in line for kw in ["Error", "error", "Traceback", "Exception", "TypeError",
                                      "AttributeError", "NameError", "ImportError", "ValueError",
                                      "SyntaxError", "IndentationError"]):
            capture = True
        if capture:
            error_lines.append(line)
            if len(error_lines) > 30:
                break

    if error_lines:
        return "\n".join(error_lines[:30])
    # Fallback: last 20 lines of stderr
    return "\n".join(lines[-20:]) if lines else "Unknown error"


def run_sandbox_executor(state: AgentState) -> AgentState:
    """LangGraph node: execute the generated Manim code."""
    start = time.time()
    state.status = JobStatus.EXECUTING

    cfg = get_config()
    assert state.generated_code is not None, "generated_code must be set"
    assert state.scene_plan is not None, "scene_plan must be set"

    quality_flag = _QUALITY_FLAGS.get(cfg.manim_quality, "-qm")

    # Create output directory
    output_dir = cfg.manim_output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write generated code to a temp file
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        prefix="manim_scene_",
        delete=False,
        encoding="utf-8",
    ) as f:
        f.write(state.generated_code)
        scene_file = Path(f.name)

    try:
        cmd = [
            sys.executable, "-m", "manim",
            quality_flag,
            "--output_file", "generated_scene",
            "--media_dir", str(output_dir),
            str(scene_file),
            "GeneratedScene",
        ]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=cfg.sandbox_timeout,
            cwd=str(output_dir),
        )

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        combined = stdout + stderr

        if proc.returncode == 0:
            # ── Success: find video file path ─────────────────────────────
            video_path: str | None = None

            # Try to extract path from Manim's output
            match = _FILE_READY_PATTERN.search(combined)
            if match:
                video_path = match.group(1)
            else:
                # Fallback: search for .mp4 files in output dir
                mp4_files = sorted(output_dir.rglob("generated_scene*.mp4"),
                                   key=lambda p: p.stat().st_mtime, reverse=True)
                if mp4_files:
                    video_path = str(mp4_files[0])

            # Estimate duration from scene plan if we can't parse it
            actual_duration = state.scene_plan.total_duration_hint_seconds

            state.execution_result = ExecutionResult(
                success=True,
                video_path=video_path,
                actual_duration_seconds=actual_duration,
                stdout=stdout,
                stderr=stderr,
            )
        else:
            # ── Failure: record for retry ─────────────────────────────────
            error_summary = _summarize_error(stderr, stdout)

            # Add to retry history
            state.retry_history.append(RetryRecord(
                attempt=state.retry_count + 1,
                code=state.generated_code,
                stderr=stderr,
                error_summary=error_summary,
            ))

            state.execution_result = ExecutionResult(
                success=False,
                stdout=stdout,
                stderr=stderr,
                error_summary=error_summary,
            )

    except subprocess.TimeoutExpired:
        error_summary = f"Manim execution timed out after {cfg.sandbox_timeout}s"
        state.retry_history.append(RetryRecord(
            attempt=state.retry_count + 1,
            code=state.generated_code,
            stderr=error_summary,
            error_summary=error_summary,
        ))
        state.execution_result = ExecutionResult(
            success=False,
            stderr=error_summary,
            error_summary=error_summary,
        )
    finally:
        # Clean up temp file
        scene_file.unlink(missing_ok=True)

    state.timings[f"sandbox_attempt_{state.retry_count}"] = time.time() - start
    return state
