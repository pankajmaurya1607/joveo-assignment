"""Job search tools package (SerpApi Google Jobs)."""

from talent_scout.tools.serpapi_jobs import (
    COUNTRY_DEFAULT_CURRENCY,
    SUPPORTED_COUNTRIES,
    SerpApiError,
    SerpApiJobsClient,
    make_search_jobs_tool,
    search_google_jobs,
)

__all__ = [
    "COUNTRY_DEFAULT_CURRENCY",
    "SUPPORTED_COUNTRIES",
    "SerpApiError",
    "SerpApiJobsClient",
    "make_search_jobs_tool",
    "search_google_jobs",
]
