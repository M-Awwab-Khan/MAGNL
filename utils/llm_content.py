"""Utilities for safely reading model response content across providers."""

from __future__ import annotations

from typing import Any


def remove_thinking_trace(content: Any) -> str:
    """Extract the 'thinking trace' portion from the LLM response content."""
    text = content
    # Assuming the thinking trace is marked by a specific delimiter, e.g. "THINKING_TRACE_START" and "THINKING_TRACE_END"
    start_marker = "<think>"
    end_marker = "</think>"
    start_idx = text.find(start_marker)
    end_idx = text.find(end_marker)

    if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
        return text[end_idx + len(end_marker) :].strip()

    return text.strip()


def normalize_response_content(content: Any) -> str:
    """Normalize LangChain content payloads into a single text string."""
    if isinstance(content, str):
        return remove_thinking_trace(content)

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

    return remove_thinking_trace(str(content))
