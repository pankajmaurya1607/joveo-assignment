"""Unified LangChain @tool wrapper supporting SerpApi Google Jobs and Adzuna."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.tools import BaseTool, tool

from talent_scout.config import Settings, get_settings
from talent_scout.tools.adzuna import AdzunaAPIError, AdzunaClient
from talent_scout.tools.serpapi_jobs import SerpApiError, SerpApiJobsClient

logger = logging.getLogger(__name__)


def make_unified_search_jobs_tool(
    *,
    settings: Settings | None = None,
    adzuna_client: AdzunaClient | None = None,
    serpapi_client: SerpApiJobsClient | None = None,
) -> BaseTool:
    """Create a LangChain @tool that searches real postings using the active Jobs API backend.

    When `JOBS_PROVIDER=auto`, prefers SerpApi Google Jobs if `SERPAPI_API_KEY` is configured,
    otherwise uses Adzuna (and automatically falls back to SerpApi if Adzuna hits 429/quota and
    a SerpApi key is available).
    """
    cfg = settings or get_settings()
    adzuna = adzuna_client
    serpapi = serpapi_client

    @tool("search_adzuna_jobs", response_format="content_and_artifact")
    def search_jobs(
        query: str,
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 30,
        page: int = 1,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Search real open job postings from the configured public Jobs API (SerpApi Google Jobs or Adzuna).

        Args:
            query: Job title or role keywords (e.g., "Data Analyst", "Software Engineer").
            location: City, state, or region (e.g., "Bangalore", "Austin, TX", or "" for country-wide).
            country: 2-letter country code ("us", "in", "gb", "ca", "au", "de", "sg", etc.).
            max_days_old: Lookback window in days (e.g., 30, 60, 90).
            results_per_page: Target postings to fetch for this call (e.g., 20-50).
            page: 1-based pagination page index.

        Returns:
            Compact JSON summary for the model and full serialized postings in the tool artifact.
        """
        # Determine backend: explicit injected clients take precedence for deterministic tests.
        use_serpapi = False
        if serpapi is not None and adzuna is None:
            use_serpapi = True
        elif adzuna is not None and serpapi is None:
            use_serpapi = False
        else:
            use_serpapi = cfg.active_jobs_provider == "serpapi"

        active_serp = serpapi or (SerpApiJobsClient(settings=cfg) if cfg.serpapi_api_key else None)
        active_adzuna = adzuna or (AdzunaClient(settings=cfg) if (cfg.adzuna_app_id and cfg.adzuna_app_key) else None)

        provider_used = "serpapi_google_jobs" if use_serpapi else "adzuna"
        try:
            if use_serpapi:
                client = active_serp or SerpApiJobsClient(settings=cfg)
                total_available, postings = client.search(
                    query=query,
                    location=location,
                    country=country,
                    max_days_old=max_days_old,
                    results_per_page=results_per_page,
                    page=page,
                )
            else:
                client = active_adzuna or AdzunaClient(settings=cfg)
                try:
                    total_available, postings = client.search(
                        query=query,
                        location=location,
                        country=country,
                        max_days_old=max_days_old,
                        results_per_page=results_per_page,
                        page=page,
                    )
                except AdzunaAPIError as exc:
                    # Seamless fallback to SerpApi if Adzuna hits 429 / quota and SerpApi is configured.
                    if exc.status_code == 429 and active_serp is not None:
                        logger.info("Adzuna rate-limited; falling back to SerpApi Google Jobs.")
                        provider_used = "serpapi_google_jobs"
                        total_available, postings = active_serp.search(
                            query=query,
                            location=location,
                            country=country,
                            max_days_old=max_days_old,
                            results_per_page=results_per_page,
                            page=page,
                        )
                    else:
                        raise

            summary = {
                "ok": True,
                "provider": provider_used,
                "query": query,
                "location": location,
                "country": country,
                "page": page,
                "max_days_old": max_days_old,
                "total_available_matching": total_available,
                "returned_count": len(postings),
                "sample_titles": [p.title for p in postings[:5]],
                "sample_locations": list(dict.fromkeys(p.location for p in postings[:8] if p.location))[:5],
            }
            artifacts = [p.model_dump() for p in postings]
            return json.dumps(summary), artifacts
        except (AdzunaAPIError, SerpApiError) as exc:
            logger.warning("Jobs tool error (%s) for query=%r: %s", provider_used, query, exc)
            error_summary = {
                "ok": False,
                "provider": provider_used,
                "error": str(exc),
                "status_code": exc.status_code,
                "retryable": exc.retryable,
                "returned_count": 0,
            }
            return json.dumps(error_summary), []

    return search_jobs
