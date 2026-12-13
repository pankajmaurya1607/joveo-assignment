"""Job search tools package."""

from talent_scout.tools.adzuna import (
    AdzunaAPIError,
    AdzunaClient,
    make_search_jobs_tool,
    search_adzuna_jobs,
)
from talent_scout.tools.job_search import make_unified_search_jobs_tool
from talent_scout.tools.serpapi_jobs import SerpApiError, SerpApiJobsClient

__all__ = [
    "AdzunaAPIError",
    "AdzunaClient",
    "SerpApiError",
    "SerpApiJobsClient",
    "make_search_jobs_tool",
    "make_unified_search_jobs_tool",
    "search_adzuna_jobs",
]
