from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass
from typing import Any

from core.config import get_config
from core.state import AgentState, JobStatus
from main import generate_animation_with_progress
from service.cloudinary_upload import upload_video_to_cloudinary
from service.webhooks import post_webhook

logger = logging.getLogger(__name__)

_NODE_MILESTONES: dict[str, tuple[str, int, str]] = {
    "math_understanding": ("planning", 10, "Planning scene and learning goals"),
    "skill_loader": ("loading_skills", 20, "Loading relevant animation skills"),
    "tts_narration": ("narrating", 35, "Generating narration audio"),
    "beat_aligner": ("aligning", 45, "Aligning narration timing to beats"),
    "code_writer": ("writing_code", 55, "Writing Manim scene code"),
    "sandbox_executor": ("rendering", 70, "Rendering animation"),
    "assembler": ("assembling", 85, "Assembling final video"),
}


@dataclass
class JobRequest:
    job_id: str
    prompt: str
    webhook_url: str
    webhook_secret: str | None = None
    canvas_id: str | None = None
    block_id: str | None = None


def _payload_base(request: JobRequest) -> dict[str, Any]:
    payload: dict[str, Any] = {"job_id": request.job_id}
    if request.canvas_id:
        payload["canvas_id"] = request.canvas_id
    if request.block_id:
        payload["block_id"] = request.block_id
    return payload


def _without_none_values(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def run_job(request: JobRequest) -> None:
    """Run one generation job end-to-end and emit webhook events."""
    cfg = get_config()
    logger.info("Job accepted (job_id=%s)", request.job_id)

    def _send_event(
        status: str,
        message: str,
        progress: int,
        *,
        extra: dict[str, Any] | None = None,
        terminal: bool = False,
    ) -> None:
        payload = _payload_base(request)
        payload.update(
            {
                "status": status,
                "message": message,
                "progress": progress,
            }
        )
        if extra:
            payload.update(extra)

        post_webhook(
            request.webhook_url,
            payload,
            webhook_secret=request.webhook_secret,
            timeout_seconds=float(cfg.manim_service_webhook_timeout),
            max_attempts=3,
            terminal_event=terminal,
        )

    def _on_progress(node_name: str, state: AgentState) -> None:
        milestone = _NODE_MILESTONES.get(node_name)
        if not milestone:
            return

        status, progress, message = milestone
        logger.info(
            "Milestone reached (job_id=%s, node=%s, status=%s)",
            request.job_id,
            node_name,
            status,
        )
        _send_event(status, message, progress)

        if node_name == "sandbox_executor" and state.execution_result:
            if state.execution_result.success:
                logger.info(
                    "Render attempt succeeded (job_id=%s, video=%s)",
                    request.job_id,
                    state.execution_result.video_path,
                )
            else:
                logger.warning(
                    "Render attempt failed (job_id=%s): %s",
                    request.job_id,
                    state.execution_result.error_summary,
                )

    try:
        final = generate_animation_with_progress(
            request.prompt,
            request.job_id,
            on_progress=_on_progress,
        )
        logger.info(
            "Pipeline finished (job_id=%s, status=%s, final_video_path=%s)",
            request.job_id,
            final.status,
            final.final_video_path,
        )

        if final.status != JobStatus.DONE or not final.final_video_path:
            raise RuntimeError(final.error or "Pipeline finished without a final video.")

        _send_event("uploading", "Uploading video to Cloudinary", 92)
        upload_result = upload_video_to_cloudinary(final.final_video_path)

        duration_seconds = upload_result.duration_seconds
        if duration_seconds is None and final.execution_result:
            duration_seconds = final.execution_result.actual_duration_seconds

        _send_event(
            "completed",
            "Video generation completed",
            100,
            extra=_without_none_values(
                {
                    "video_url": upload_result.secure_url,
                    "public_id": upload_result.public_id,
                    "resource_type": upload_result.resource_type,
                    "title": final.scene_plan.title if final.scene_plan else None,
                    "duration_seconds": duration_seconds,
                }
            ),
            terminal=True,
        )
        logger.info(
            "Job completed (job_id=%s, video_url=%s)",
            request.job_id,
            upload_result.secure_url,
        )
    except Exception as exc:
        error_message = str(exc)
        error_details = traceback.format_exc()
        logger.exception("Job failed (job_id=%s): %s", request.job_id, error_message)
        _send_event(
            "failed",
            "Video generation failed",
            100,
            extra={"error": f"{error_message}\n{error_details}"},
            terminal=True,
        )
