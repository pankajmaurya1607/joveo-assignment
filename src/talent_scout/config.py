"""Application configuration loaded from environment variables and defaults."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Talent Market Scout Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Primary LLM configuration
    llm_provider: Literal["gemini", "openai", "anthropic"] = Field(
        default="gemini",
        description="Primary LLM provider (gemini, openai, or anthropic).",
    )
    llm_model: str = Field(
        default="",
        description="Optional explicit primary model name; empty selects provider default.",
    )

    # Optional fallback LLM configuration
    fallback_llm_provider: Literal["", "gemini", "openai", "anthropic"] = Field(
        default="",
        description="Optional fallback provider if the primary model fails or returns invalid schema.",
    )
    fallback_llm_model: str = Field(
        default="",
        description="Optional explicit fallback model name.",
    )

    # Provider API keys
    gemini_api_key: str = Field(default="", description="Google Gemini API key.")
    google_api_key: str = Field(default="", description="Alternative env var for Gemini API key.")
    openai_api_key: str = Field(default="", description="OpenAI API key.")
    anthropic_api_key: str = Field(default="", description="Anthropic API key.")

    # Jobs Data API (serpapi | adzuna | auto)
    jobs_provider: Literal["auto", "serpapi", "adzuna"] = Field(
        default="auto",
        description="Jobs API backend ('auto' prefers SerpApi if SERPAPI_API_KEY is set, else Adzuna).",
    )
    serpapi_api_key: str = Field(default="", description="SerpApi key for engine=google_jobs.")
    adzuna_app_id: str = Field(default="", description="Adzuna application ID.")
    adzuna_app_key: str = Field(default="", description="Adzuna application key.")
    adzuna_default_country: str = Field(
        default="us",
        description="Default 2-letter country code when location leaves country implicit.",
    )
    adzuna_timeout_seconds: float = Field(default=15.0, description="HTTP timeout per jobs API request.")

    @property
    def active_jobs_provider(self) -> Literal["serpapi", "adzuna"]:
        """Resolve which jobs API backend to use based on configuration and available keys."""
        if self.jobs_provider in ("serpapi", "adzuna"):
            return self.jobs_provider
        if self.serpapi_api_key.strip():
            return "serpapi"
        return "adzuna"

    # Agent tuning
    min_relevant_postings: int = Field(
        default=10,
        ge=1,
        description="Minimum relevant postings before broadening search (up to max_search_retries).",
    )
    target_postings: int = Field(
        default=50,
        ge=5,
        description="Target postings count guiding tool pagination and search plan.",
    )
    max_postings_cap: int = Field(
        default=250,
        ge=20,
        description="Safety cap on total raw postings retained per run to prevent runaway API usage.",
    )
    batch_size: int = Field(
        default=25,
        ge=5,
        le=100,
        description="Number of postings analyzed per parallel LLM Send worker.",
    )
    max_search_retries: int = Field(
        default=2,
        ge=0,
        le=2,
        description="Maximum search-broadening retries when too few relevant postings are found.",
    )
    require_plan_approval: bool = Field(
        default=False,
        description="When true, enables the optional second HITL pause to approve/edit the search plan.",
    )

    @property
    def effective_gemini_key(self) -> str:
        """Return whichever Gemini/Google key is populated."""
        return self.gemini_api_key or self.google_api_key

    def resolved_model_name(self, provider: str, explicit: str) -> str:
        """Resolve the default model identifier for a provider when not explicitly set."""
        if explicit.strip():
            return explicit.strip()
        defaults = {
            "gemini": "gemini-3.5-flash-lite",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-haiku-latest",
        }
        return defaults.get(provider, "gemini-2.5-flash")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
