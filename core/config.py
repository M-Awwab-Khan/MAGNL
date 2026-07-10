"""
core/config.py

Centralised configuration loaded from environment variables.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@lru_cache(maxsize=1)
def get_config() -> "Config":
    return Config()


class Config:
    # LLM
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o")
    google_model: str = os.getenv("GOOGLE_MODEL", "gemini-pro")
    groq_model: str = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")

    # TTS
    deepgram_api_key: str = os.getenv("DEEPGRAM_API_KEY", "")

    # Manim
    manim_quality: str = os.getenv("MANIM_QUALITY", "medium_quality")
    manim_output_dir: Path = Path(os.getenv("MANIM_OUTPUT_DIR", "./output"))

    # Skills
    skills_dir: Path = Path(os.getenv("SKILLS_DIR", "./skills_loader/skills"))

    # Execution
    sandbox_timeout: int = int(os.getenv("SANDBOX_TIMEOUT", "120"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "3"))
    manim_service_webhook_timeout: int = int(
        os.getenv("MANIM_SERVICE_WEBHOOK_TIMEOUT", "10")
    )

    # Cloudinary
    cloudinary_cloud_name: str = os.getenv("CLOUDINARY_CLOUD_NAME", "")
    cloudinary_api_key: str = os.getenv("CLOUDINARY_API_KEY", "")
    cloudinary_api_secret: str = os.getenv("CLOUDINARY_API_SECRET", "")
    cloudinary_folder: str = os.getenv("CLOUDINARY_FOLDER", "axion/generated-videos")

    def validate(self) -> list[str]:
        """Return list of missing required config keys."""
        missing = []
        if not self.google_api_key and not self.openai_api_key:
            missing.append("GOOGLE_API_KEY or OPENAI_API_KEY")
        if not self.deepgram_api_key:
            missing.append("DEEPGRAM_API_KEY")
        return missing

    def validate_cloudinary(self) -> list[str]:
        missing = []
        if not self.cloudinary_cloud_name:
            missing.append("CLOUDINARY_CLOUD_NAME")
        if not self.cloudinary_api_key:
            missing.append("CLOUDINARY_API_KEY")
        if not self.cloudinary_api_secret:
            missing.append("CLOUDINARY_API_SECRET")
        return missing
