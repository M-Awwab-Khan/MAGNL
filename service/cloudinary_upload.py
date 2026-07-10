from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cloudinary
import cloudinary.uploader

from core.config import get_config

logger = logging.getLogger(__name__)


@dataclass
class CloudinaryUploadResult:
    secure_url: str
    public_id: str
    resource_type: str
    duration_seconds: float | None


def upload_video_to_cloudinary(video_path: str | Path) -> CloudinaryUploadResult:
    """Upload a local mp4 file to Cloudinary and return normalized metadata."""
    cfg = get_config()
    missing = cfg.validate_cloudinary()
    if missing:
        raise RuntimeError(
            f"Missing required Cloudinary environment variables: {', '.join(missing)}"
        )

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Final video does not exist: {path}")

    cloudinary.config(
        cloud_name=cfg.cloudinary_cloud_name,
        api_key=cfg.cloudinary_api_key,
        api_secret=cfg.cloudinary_api_secret,
        secure=True,
    )

    logger.info("Starting Cloudinary upload for %s", path)
    response: dict[str, Any] = cloudinary.uploader.upload(
        str(path),
        resource_type="video",
        folder=cfg.cloudinary_folder,
    )

    secure_url = str(response.get("secure_url") or "")
    public_id = str(response.get("public_id") or "")
    resource_type = str(response.get("resource_type") or "video")
    duration_value = response.get("duration")
    duration_seconds = (
        float(duration_value) if isinstance(duration_value, (int, float)) else None
    )

    if not secure_url or not public_id:
        raise RuntimeError(
            "Cloudinary upload response missing required fields (secure_url/public_id)."
        )

    logger.info("Cloudinary upload succeeded (public_id=%s)", public_id)
    return CloudinaryUploadResult(
        secure_url=secure_url,
        public_id=public_id,
        resource_type=resource_type,
        duration_seconds=duration_seconds,
    )

