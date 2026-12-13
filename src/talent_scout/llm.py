"""LLM factory with provider abstraction, structured-output retries, and fallback support."""

from __future__ import annotations

import logging
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from talent_scout.config import Settings, get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _build_chat_model(provider: str, model_name: str, settings: Settings, temperature: float = 0.0) -> BaseChatModel:
    """Instantiate a LangChain chat model for the given provider."""
    resolved_model = settings.resolved_model_name(provider, model_name)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = settings.effective_gemini_key
        if not api_key:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in environment/.env.")
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "google_api_key": api_key,
        }
        if not resolved_model.startswith("gemini-3"):
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment/.env.")
        return ChatOpenAI(
            model=resolved_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set in environment/.env.")
        return ChatAnthropic(
            model=resolved_model,
            api_key=settings.anthropic_api_key,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}. Expected gemini, openai, or anthropic.")


def get_chat_model(settings: Settings | None = None, temperature: float = 0.0) -> BaseChatModel:
    """Build the configured primary chat model, optionally attaching a fallback model."""
    cfg = settings or get_settings()
    primary = _build_chat_model(cfg.llm_provider, cfg.llm_model, cfg, temperature=temperature)

    if cfg.fallback_llm_provider:
        try:
            fallback = _build_chat_model(
                cfg.fallback_llm_provider,
                cfg.fallback_llm_model,
                cfg,
                temperature=temperature,
            )
            return primary.with_fallbacks([fallback])  # type: ignore[return-value]
        except Exception as exc:  # pragma: no cover - defensive fallback setup
            logger.warning("Could not configure fallback LLM (%s): %s", cfg.fallback_llm_provider, exc)

    return primary


def build_structured_runnable(
    schema: type[T],
    settings: Settings | None = None,
    temperature: float = 0.0,
    max_retries: int = 2,
) -> Any:
    """Create a structured-output runnable with automatic retries and optional fallback model.

    Uses LangChain's `with_structured_output(schema)` plus `.with_retry(...)` so malformed
    outputs or transient rate-limit/network errors recover cleanly.
    """
    cfg = settings or get_settings()
    primary = _build_chat_model(cfg.llm_provider, cfg.llm_model, cfg, temperature=temperature)
    primary_structured = primary.with_structured_output(schema).with_retry(
        stop_after_attempt=max_retries + 1,
        wait_exponential_jitter=True,
    )

    if cfg.fallback_llm_provider:
        try:
            fallback = _build_chat_model(
                cfg.fallback_llm_provider,
                cfg.fallback_llm_model,
                cfg,
                temperature=temperature,
            )
            fallback_structured = fallback.with_structured_output(schema).with_retry(
                stop_after_attempt=2,
                wait_exponential_jitter=True,
            )
            return primary_structured.with_fallbacks([fallback_structured])
        except Exception as exc:  # pragma: no cover
            logger.warning("Fallback structured model skipped: %s", exc)

    return primary_structured
