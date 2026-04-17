"""Utilities for safely reading model response content across providers."""

from __future__ import annotations

from typing import Any


def normalize_response_content(content: Any) -> str:
    """Normalize LangChain content payloads into a single text string."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)

    return str(content)
