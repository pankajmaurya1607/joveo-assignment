"""Adzuna Jobs API client and LangChain @tool wrapper with retry and error resilience."""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import time
from typing import Any

import httpx
from langchain_core.tools import BaseTool, tool

from talent_scout.config import Settings, get_settings
from talent_scout.schemas import JobPosting

logger = logging.getLogger(__name__)

SUPPORTED_ADZUNA_COUNTRIES: frozenset[str] = frozenset(
    {"at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb", "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za"}
)

COUNTRY_DEFAULT_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: str | None) -> str:
    """Strip HTML tags and normalize whitespace."""
    if not value:
        return ""
    unescaped = html.unescape(value)
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", no_tags).strip()


class AdzunaAPIError(RuntimeError):
    """Structured error raised when Adzuna API calls fail after retries."""

    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class AdzunaClient:
    """HTTP client for the Adzuna v1 Jobs Search API with backoff retries."""

    BASE_URL = "https://api.adzuna.com/v1/api/jobs"

    def __init__(
        self,
        app_id: str | None = None,
        app_key: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        http_client: httpx.Client | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.app_id = app_id if app_id is not None else cfg.adzuna_app_id
        self.app_key = app_key if app_key is not None else cfg.adzuna_app_key
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else cfg.adzuna_timeout_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self._external_client = http_client

    def _validate_credentials(self) -> None:
        if not self.app_id or not self.app_key:
            raise AdzunaAPIError(
                "Adzuna credentials missing: set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env.",
                retryable=False,
            )

    @staticmethod
    def normalize_country(country: str) -> str:
        """Normalize common aliases (e.g., 'uk' -> 'gb', 'usa' -> 'us') to Adzuna codes."""
        code = (country or "us").strip().lower()
        aliases = {"uk": "gb", "usa": "us", "india": "in", "united states": "us", "united kingdom": "gb"}
        code = aliases.get(code, code)
        if code not in SUPPORTED_ADZUNA_COUNTRIES:
            return "us"
        return code

    @staticmethod
    def _parse_posting(raw: dict[str, Any], country: str, query_used: str) -> JobPosting:
        title = _clean_text(str(raw.get("title", ""))) or "Untitled Role"
        company_obj = raw.get("company") or {}
        company = _clean_text(company_obj.get("display_name")) if isinstance(company_obj, dict) else ""
        company = company or "Unknown"

        loc_obj = raw.get("location") or {}
        location = _clean_text(loc_obj.get("display_name")) if isinstance(loc_obj, dict) else ""

        raw_id = str(raw.get("id") or "").strip()
        if not raw_id:
            digest = hashlib.sha1(f"{title}|{company}|{location}|{raw.get('redirect_url', '')}".encode()).hexdigest()[:16]
            raw_id = f"hash_{digest}"

        salary_min = raw.get("salary_min")
        salary_max = raw.get("salary_max")
        predicted_raw = raw.get("salary_is_predicted")
        salary_is_predicted = str(predicted_raw).strip().lower() in {"1", "true", "yes"}

        parsed_min = float(salary_min) if isinstance(salary_min, (int, float)) and salary_min > 0 else None
        parsed_max = float(salary_max) if isinstance(salary_max, (int, float)) and salary_max > 0 else None
        currency = COUNTRY_DEFAULT_CURRENCY.get(country, "USD") if (parsed_min or parsed_max) else ""

        return JobPosting(
            posting_id=raw_id,
            title=title,
            company=company,
            location=location,
            country_code=country,
            created_at=str(raw.get("created") or ""),
            description=_clean_text(raw.get("description")),
            salary_min=parsed_min,
            salary_max=parsed_max,
            salary_currency=currency,
            salary_period="annual" if (parsed_min or parsed_max) else "unknown",
            salary_is_predicted=salary_is_predicted,
            contract_type=str(raw.get("contract_type") or ""),
            contract_time=str(raw.get("contract_time") or ""),
            redirect_url=str(raw.get("redirect_url") or ""),
            source="adzuna",
            search_query_used=query_used,
        )

    def search(
        self,
        query: str,
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> tuple[int, list[JobPosting]]:
        """Execute one Adzuna search page with automatic retries on 429/5xx/timeouts."""
        self._validate_credentials()
        norm_country = self.normalize_country(country)
        clamped_per_page = max(1, min(50, int(results_per_page)))
        clamped_page = max(1, int(page))
        clamped_days = max(1, min(365, int(max_days_old)))

        url = f"{self.BASE_URL}/{norm_country}/search/{clamped_page}"
        params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": query.strip(),
            "results_per_page": clamped_per_page,
            "max_days_old": clamped_days,
            "content-type": "application/json",
        }
        if location and location.strip():
            params["where"] = location.strip()

        last_error: AdzunaAPIError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self._external_client is not None:
                    resp = self._external_client.get(url, params=params, timeout=self.timeout_seconds)
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.get(url, params=params)

                if resp.status_code == 429:
                    retry_after_raw = resp.headers.get("Retry-After", "")
                    delay = float(retry_after_raw) if retry_after_raw.isdigit() else self.backoff_base_seconds * (2**attempt)
                    last_error = AdzunaAPIError("Adzuna rate limit hit (HTTP 429).", status_code=429, retryable=True)
                    if attempt < self.max_retries:
                        time.sleep(min(delay, 10.0))
                        continue
                    raise last_error

                if resp.status_code >= 500:
                    last_error = AdzunaAPIError(
                        f"Adzuna server error (HTTP {resp.status_code}).",
                        status_code=resp.status_code,
                        retryable=True,
                    )
                    if attempt < self.max_retries:
                        time.sleep(self.backoff_base_seconds * (2**attempt))
                        continue
                    raise last_error

                if resp.status_code in (401, 403):
                    raise AdzunaAPIError(
                        f"Adzuna authentication failed (HTTP {resp.status_code}). Check ADZUNA_APP_ID / ADZUNA_APP_KEY.",
                        status_code=resp.status_code,
                        retryable=False,
                    )

                if resp.status_code >= 400:
                    raise AdzunaAPIError(
                        f"Adzuna bad request (HTTP {resp.status_code}): {resp.text[:200]}",
                        status_code=resp.status_code,
                        retryable=False,
                    )

                payload = resp.json()
                total_available = int(payload.get("count") or 0)
                raw_results = payload.get("results") or []
                query_label = f"{query.strip()} | {location.strip() or norm_country} (p{clamped_page})"
                postings = [self._parse_posting(item, norm_country, query_label) for item in raw_results]
                return total_available, postings

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = AdzunaAPIError(f"Network/timeout error calling Adzuna: {exc}", retryable=True)
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise last_error from exc
            except ValueError as exc:
                raise AdzunaAPIError(f"Invalid JSON payload from Adzuna: {exc}", retryable=False) from exc

        raise last_error or AdzunaAPIError("Unknown Adzuna API error.")


def make_search_jobs_tool(client: AdzunaClient | None = None) -> BaseTool:
    """Create a LangChain @tool bound to a specific AdzunaClient instance."""
    adzuna = client or AdzunaClient()

    @tool("search_adzuna_jobs", response_format="content_and_artifact")
    def search_adzuna_jobs(
        query: str,
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Search real open job postings from the Adzuna Jobs API.

        Args:
            query: Job title or role keywords (e.g., "Data Analyst", "Software Engineer").
            location: City, state, or region (e.g., "Bangalore", "Austin, TX", or "" for country-wide).
            country: 2-letter Adzuna country code ("us", "in", "gb", "ca", "au", "de", "sg", etc.).
            max_days_old: Lookback window in days (e.g., 30, 60, 90).
            results_per_page: Number of postings to return on this page (1 to 50).
            page: 1-based pagination page index.

        Returns:
            Compact JSON summary for the model and full serialized postings in the tool artifact.
        """
        try:
            total_available, postings = adzuna.search(
                query=query,
                location=location,
                country=country,
                max_days_old=max_days_old,
                results_per_page=results_per_page,
                page=page,
            )
            summary = {
                "ok": True,
                "query": query,
                "location": location,
                "country": adzuna.normalize_country(country),
                "page": page,
                "max_days_old": max_days_old,
                "total_available_matching": total_available,
                "returned_count": len(postings),
                "sample_titles": [p.title for p in postings[:5]],
                "sample_locations": list(dict.fromkeys(p.location for p in postings[:8] if p.location))[:5],
            }
            artifacts = [p.model_dump() for p in postings]
            return json.dumps(summary), artifacts
        except AdzunaAPIError as exc:
            logger.warning("Adzuna tool error for query=%r: %s", query, exc)
            error_summary = {
                "ok": False,
                "error": str(exc),
                "status_code": exc.status_code,
                "retryable": exc.retryable,
                "returned_count": 0,
            }
            return json.dumps(error_summary), []

    return search_adzuna_jobs


# Default singleton tool export for standard usage and schema inspection.
search_adzuna_jobs = make_search_jobs_tool()
