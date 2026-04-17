"""
core/llm.py

Factory for LLM clients. The orchestrator uses this to route tasks
to the most appropriate model:
  - Claude:  deep reasoning, math understanding, narration writing
  - GPT-4o:  code generation (strong at Python/Manim patterns)
"""

from __future__ import annotations

from enum import Enum

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.language_models import BaseChatModel

from core.config import get_config


class LLMTask(str, Enum):
    ORCHESTRATION = "orchestration"  # → Claude  (reasoning)
    MATH_UNDERSTANDING = "math"  # → Claude  (conceptual)
    SKILL_SELECTION = "skill_selection"  # → Claude  (retrieval planning)
    CODE_GENERATION = "code"  # → GPT-4o  (Python/Manim)
    CODE_DEBUG = "code_debug"  # → GPT-4o  (fix errors)
    NARRATION = "narration"  # → Claude  (prose writing)


# Which provider handles each task type
_TASK_ROUTING: dict[LLMTask, str] = {
    LLMTask.ORCHESTRATION: "google",
    LLMTask.MATH_UNDERSTANDING: "google",
    LLMTask.SKILL_SELECTION: "google",
    LLMTask.CODE_GENERATION: "openai",
    LLMTask.CODE_DEBUG: "openai",
    LLMTask.NARRATION: "google",
}


def get_llm(task: LLMTask, temperature: float = 0.2) -> tuple[BaseChatModel, str]:
    """
    Returns (llm_instance, model_name_used).
    Falls back to whichever provider is configured if the preferred one is missing.
    """
    cfg = get_config()
    preferred = _TASK_ROUTING[task]

    # Determine which providers are available
    has_google = bool(cfg.google_api_key)
    has_openai = bool(cfg.openai_api_key)

    if not has_google and not has_openai:
        raise RuntimeError(
            "No LLM API keys configured. Set google_API_KEY or OPENAI_API_KEY."
        )

    # Resolve provider with fallback
    provider = preferred
    if provider == "google" and not has_google:
        provider = "openai"
    elif provider == "openai" and not has_openai:
        provider = "google"

    if provider == "google":
        return (
            ChatGoogleGenerativeAI(
                model=cfg.google_model,
                api_key=cfg.google_api_key,
                temperature=temperature,
                max_tokens=8192,
            ),
            cfg.google_model,
        )
    else:
        return (
            ChatOpenAI(
                model=cfg.openai_model,
                api_key=cfg.openai_api_key,
                temperature=temperature,
                max_tokens=8192,
            ),
            cfg.openai_model,
        )
