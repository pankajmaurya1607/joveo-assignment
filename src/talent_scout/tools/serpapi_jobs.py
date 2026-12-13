"""SerpApi Google Jobs client and LangChain @tool wrapper."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from langchain_core.tools import BaseTool, tool

from talent_scout.config import Settings, get_settings
from talent_scout.schemas import JobPosting, SalaryPeriod

logger = logging.getLogger(__name__)

SUPPORTED_COUNTRIES: frozenset[str] = frozenset(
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

_CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "$": "USD",
    "US$": "USD",
    "₹": "INR",
    "RS": "INR",
    "RS.": "INR",
    "INR": "INR",
    "£": "GBP",
    "GBP": "GBP",
    "€": "EUR",
    "EUR": "EUR",
    "USD": "USD",
    "CAD": "CAD",
    "C$": "CAD",
    "AUD": "AUD",
    "A$": "AUD",
    "SGD": "SGD",
    "S$": "SGD",
}


class SerpApiError(RuntimeError):
    """Structured error raised when SerpApi calls fail."""

    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def parse_posted_at(posted_at: str, now: datetime | None = None) -> str:
    """Convert relative Google Jobs age strings (e.g. '3 days ago', '9 hours ago') into ISO timestamps."""
    text = (posted_at or "").strip().lower()
    if not text:
        return ""
    ref = now or datetime.now(UTC)
    if any(tok in text for tok in ("just posted", "today", "moments ago")):
        return ref.isoformat()
    if "yesterday" in text:
        return (ref - timedelta(days=1)).isoformat()

    m = re.search(r"(\d+)\+?\s*(minute|min|hour|hr|day|week|wk|month|mo)s?", text)
    if not m:
        return ""
    val = int(m.group(1))
    unit = m.group(2)
    if unit.startswith(("minute", "min")):
        dt = ref - timedelta(minutes=val)
    elif unit.startswith(("hour", "hr")):
        dt = ref - timedelta(hours=val)
    elif unit == "day":
        dt = ref - timedelta(days=val)
    elif unit.startswith(("week", "wk")):
        dt = ref - timedelta(weeks=val)
    else:
        dt = ref - timedelta(days=val * 30)
    return dt.isoformat()


def parse_salary_text(
    salary_text: str,
    default_currency: str = "USD",
) -> tuple[float | None, float | None, str, SalaryPeriod]:
    """Parse Google Jobs salary extension strings like '$80K - $110K a year' or '₹8L–₹12L a year'."""
    raw = (salary_text or "").strip()
    if not raw:
        return None, None, "", "unknown"

    lower = raw.lower()
    period: SalaryPeriod = "unknown"
    if any(k in lower for k in ("hour", "/hr", "per hr", "an hour")):
        period = "hourly"
    elif any(k in lower for k in ("month", "/mo", "per mo", "a month")):
        period = "monthly"
    elif any(k in lower for k in ("year", "annual", "annum", "/yr", "per yr", "lpa")):
        period = "annual"

    currency = default_currency.upper() or "USD"
    for sym, code in sorted(_CURRENCY_SYMBOL_MAP.items(), key=lambda kv: -len(kv[0])):
        if sym in raw.upper():
            currency = code
            break
    if "lpa" in lower or "lakh" in lower or "₹" in raw:
        currency = "INR"

    num_matches = re.findall(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMlLtT]|lakh|lakhs|lpa)?", raw)
    values: list[float] = []
    for num_str, suffix in num_matches:
        try:
            num = float(num_str.replace(",", ""))
        except ValueError:
            continue
        suf = (suffix or "").lower()
        if suf in {"k", "t"}:
            num *= 1_000.0
        elif suf in {"l", "lakh", "lakhs", "lpa"}:
            num *= 100_000.0
            if period == "unknown":
                period = "annual"
        elif suf == "m":
            num *= 1_000_000.0
        if num > 0:
            values.append(num)

    if not values:
        return None, None, "", "unknown"
    if len(values) == 1:
        return values[0], values[0], currency, period
    return min(values[0], values[1]), max(values[0], values[1]), currency, period


class SerpApiJobsClient:
    """HTTP client for SerpApi Google Jobs (engine=google_jobs)."""

    BASE_URL = "https://serpapi.com/search.json"

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int = 2,
        backoff_base_seconds: float = 1.0,
        http_client: httpx.Client | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.api_key = api_key if api_key is not None else cfg.serpapi_api_key
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else cfg.request_timeout_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self._external_client = http_client

    def _validate_credentials(self) -> None:
        if not self.api_key:
            raise SerpApiError(
                "SerpApi key missing: set SERPAPI_API_KEY in .env (free tier: 250 searches/month at serpapi.com).",
                retryable=False,
            )

    @staticmethod
    def normalize_country(country: str) -> str:
        """Normalize common aliases (e.g., 'uk' -> 'gb', 'india' -> 'in') to 2-letter ISO codes."""
        code = (country or "us").strip().lower()
        aliases = {"uk": "gb", "usa": "us", "india": "in", "united states": "us", "united kingdom": "gb"}
        code = aliases.get(code, code)
        if code not in SUPPORTED_COUNTRIES and len(code) != 2:
            return "us"
        return code

    @staticmethod
    def _parse_job(raw: dict[str, Any], country: str, query_label: str) -> JobPosting:
        title = str(raw.get("title") or "").strip() or "Untitled Role"
        company = str(raw.get("company_name") or "").strip() or "Unknown"
        location = str(raw.get("location") or "").strip()
        description = str(raw.get("description") or "").strip()

        ext = raw.get("detected_extensions") or {}
        if not isinstance(ext, dict):
            ext = {}
        posted_at = str(ext.get("posted_at") or "")
        created_iso = parse_posted_at(posted_at)

        default_cur = COUNTRY_DEFAULT_CURRENCY.get(country, "USD")
        salary_str = str(ext.get("salary") or "")
        sal_min, sal_max, sal_cur, sal_period = parse_salary_text(salary_str, default_currency=default_cur)

        apply_opts = raw.get("apply_options") or []
        apply_link = ""
        if isinstance(apply_opts, list) and apply_opts and isinstance(apply_opts[0], dict):
            apply_link = str(apply_opts[0].get("link") or "")
        redirect_url = str(raw.get("share_link") or apply_link or "")

        raw_id = str(raw.get("job_id") or "").strip()
        if raw_id:
            posting_id = f"serp_{hashlib.sha1(raw_id.encode()).hexdigest()[:16]}"
        else:
            digest = hashlib.sha1(f"{title}|{company}|{location}|{redirect_url}".encode()).hexdigest()[:16]
            posting_id = f"serp_{digest}"

        return JobPosting(
            posting_id=posting_id,
            title=title,
            company=company,
            location=location,
            country_code=country,
            created_at=created_iso,
            description=description,
            salary_min=sal_min,
            salary_max=sal_max,
            salary_currency=sal_cur,
            salary_period=sal_period,
            salary_is_predicted=False,
            contract_type=str(ext.get("schedule_type") or ""),
            contract_time="",
            redirect_url=redirect_url,
            source="serpapi_google_jobs",
            search_query_used=query_label,
        )

    def _fetch_one_request(self, params: dict[str, Any]) -> dict[str, Any]:
        last_err: SerpApiError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self._external_client is not None:
                    resp = self._external_client.get(self.BASE_URL, params=params, timeout=self.timeout_seconds)
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.get(self.BASE_URL, params=params)

                if resp.status_code == 429:
                    last_err = SerpApiError("SerpApi rate limit hit (HTTP 429).", status_code=429, retryable=True)
                    if attempt < self.max_retries:
                        time.sleep(self.backoff_base_seconds * (2**attempt))
                        continue
                    raise last_err

                if resp.status_code >= 500:
                    last_err = SerpApiError(
                        f"SerpApi server error (HTTP {resp.status_code}).",
                        status_code=resp.status_code,
                        retryable=True,
                    )
                    if attempt < self.max_retries:
                        time.sleep(self.backoff_base_seconds * (2**attempt))
                        continue
                    raise last_err

                if resp.status_code in (401, 403):
                    raise SerpApiError(
                        f"SerpApi authentication failed (HTTP {resp.status_code}). Check SERPAPI_API_KEY.",
                        status_code=resp.status_code,
                        retryable=False,
                    )

                data = resp.json()
                if resp.status_code >= 400 or data.get("error"):
                    err_msg = str(data.get("error") or resp.text[:200])
                    raise SerpApiError(f"SerpApi error ({resp.status_code}): {err_msg}", status_code=resp.status_code)
                return data
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = SerpApiError(f"Network/timeout error calling SerpApi: {exc}", retryable=True)
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise last_err from exc
            except ValueError as exc:
                raise SerpApiError(f"Invalid JSON payload from SerpApi: {exc}", retryable=False) from exc

        raise last_err or SerpApiError("Unknown SerpApi error.")

    def search(
        self,
        query: str,
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 30,
        page: int = 1,
    ) -> tuple[int, list[JobPosting]]:
        """Search Google Jobs via SerpApi, following up to 3 pages via next_page_token."""
        self._validate_credentials()
        norm_country = self.normalize_country(country)
        loc_clean = (location or "").strip()

        base_params: dict[str, Any] = {
            "engine": "google_jobs",
            "q": query.strip(),
            "hl": "en",
            "gl": norm_country,
            "api_key": self.api_key,
        }
        if loc_clean:
            base_params["location"] = loc_clean

        try:
            first_data = self._fetch_one_request(base_params)
        except SerpApiError as exc:
            err_lower = str(exc).lower()
            if "hasn't returned any results" in err_lower or "no results" in err_lower:
                return 0, []
            if exc.status_code == 400 and loc_clean and "location" in err_lower:
                fallback_params = {k: v for k, v in base_params.items() if k != "location"}
                fallback_params["q"] = f"{query.strip()} in {loc_clean}"
                try:
                    first_data = self._fetch_one_request(fallback_params)
                except SerpApiError as fb_exc:
                    if "hasn't returned any results" in str(fb_exc).lower():
                        return 0, []
                    raise
                base_params = fallback_params
            else:
                raise

        pages_wanted = max(1, min(3, (max(1, results_per_page) + 9) // 10))
        all_raw: list[dict[str, Any]] = list(first_data.get("jobs_results") or [])
        pagination = first_data.get("serpapi_pagination") or {}
        next_token = pagination.get("next_page_token")

        current_page = 1
        while next_token and current_page < pages_wanted and len(all_raw) < results_per_page:
            current_page += 1
            page_params = {**base_params, "next_page_token": next_token}
            try:
                page_data = self._fetch_one_request(page_params)
            except SerpApiError as exc:
                if "hasn't returned any results" in str(exc).lower() or "no results" in str(exc).lower():
                    break
                logger.warning("SerpApi pagination page %d stopped cleanly: %s", current_page, exc)
                break
            batch = page_data.get("jobs_results") or []
            if not batch:
                break
            all_raw.extend(batch)
            next_token = (page_data.get("serpapi_pagination") or {}).get("next_page_token")

        query_label = f"{query.strip()} | {loc_clean or norm_country} (serpapi p{page})"
        postings = [self._parse_job(item, norm_country, query_label) for item in all_raw[:results_per_page]]
        return len(all_raw), postings


def make_search_jobs_tool(client: SerpApiJobsClient | None = None, settings: Settings | None = None) -> BaseTool:
    """Create a LangChain @tool bound to SerpApiJobsClient."""
    serp = client or SerpApiJobsClient(settings=settings)

    @tool("search_google_jobs", response_format="content_and_artifact")
    def search_google_jobs(
        query: str,
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 30,
        page: int = 1,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Search real open job postings via SerpApi Google Jobs (engine=google_jobs).

        Args:
            query: Job title or role keywords (e.g., "Data Analyst", "Backend Software Engineer").
            location: City, state, or region (e.g., "Bangalore", "Austin, TX", or "" for country-wide).
            country: 2-letter country code ("us", "in", "gb", "ca", "au", "de", "sg", etc.).
            max_days_old: Lookback window in days (e.g., 30, 60, 90).
            results_per_page: Target number of postings to retrieve (1 to 30 per call via pagination).
            page: 1-based page hint.

        Returns:
            Compact JSON summary for the model and full serialized postings in the tool artifact.
        """
        try:
            total_available, postings = serp.search(
                query=query,
                location=location,
                country=country,
                max_days_old=max_days_old,
                results_per_page=results_per_page,
                page=page,
            )
            summary = {
                "ok": True,
                "provider": "serpapi_google_jobs",
                "query": query,
                "location": location,
                "country": serp.normalize_country(country),
                "page": page,
                "max_days_old": max_days_old,
                "total_available_matching": total_available,
                "returned_count": len(postings),
                "sample_titles": [p.title for p in postings[:5]],
                "sample_locations": list(dict.fromkeys(p.location for p in postings[:8] if p.location))[:5],
            }
            artifacts = [p.model_dump() for p in postings]
            return json.dumps(summary), artifacts
        except SerpApiError as exc:
            logger.warning("SerpApi jobs tool error for query=%r: %s", query, exc)
            error_summary = {
                "ok": False,
                "provider": "serpapi_google_jobs",
                "error": str(exc),
                "status_code": exc.status_code,
                "retryable": exc.retryable,
                "returned_count": 0,
            }
            return json.dumps(error_summary), []

    return search_google_jobs


search_google_jobs = make_search_jobs_tool()
