"""Deterministic deduplication, skill normalization, salary normalization, and metric aggregation."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from statistics import median
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from talent_scout.config import Settings, get_settings
from talent_scout.schemas import (
    ConfidenceLevel,
    EmployerCount,
    JobPosting,
    MarketMetrics,
    ParsedRequest,
    PostingExtraction,
    RecencyBreakdown,
    SkillCount,
)
from talent_scout.tools.adzuna import COUNTRY_DEFAULT_CURRENCY

# Deterministic canonicalization table to merge spelling/alias variants cleanly.
_SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre": "PostgreSQL",
    "psql": "PostgreSQL",
    "py": "Python",
    "python3": "Python",
    "python 3": "Python",
    "js": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "k8s": "Kubernetes",
    "kube": "Kubernetes",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "advanced excel": "Excel",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "ms azure": "Azure",
    "microsoft azure": "Azure",
    "reactjs": "React",
    "react.js": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "sql server": "SQL Server",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "t-sql": "SQL Server",
    "tsql": "SQL Server",
    "mysql": "MySQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "ml": "Machine Learning",
    "ai": "AI",
    "gen ai": "Generative AI",
    "genai": "Generative AI",
    "llms": "LLMs",
    "llm": "LLMs",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful apis": "REST APIs",
    "restful api": "REST APIs",
    "data visualization": "Data Visualization",
    "data viz": "Data Visualization",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "etl": "ETL",
    "elt": "ELT",
    "dbt": "dbt",
    "pyspark": "PySpark",
    "apache spark": "Apache Spark",
    "spark": "Apache Spark",
    "apache airflow": "Apache Airflow",
    "airflow": "Apache Airflow",
    "git": "Git",
    "github": "Git",
    "c#": "C#",
    "c++": "C++",
    "golang": "Go",
}

# Approximate reference FX rates -> 1 unit of currency in USD (documented transparently in Run notes).
_FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.0118,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.75,
    "CHF": 1.13,
    "NZD": 0.59,
    "BRL": 0.17,
    "PLN": 0.25,
    "ZAR": 0.055,
    "MXN": 0.050,
}

_HOURLY_THRESHOLD_CURRENCIES = frozenset({"USD", "GBP", "EUR", "CAD", "AUD", "SGD", "CHF", "NZD"})


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize skill spelling variants into a single canonical label."""
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip(" .,:;/-"))
    if not cleaned:
        return ""
    key = cleaned.lower()
    if key in _SKILL_ALIASES:
        return _SKILL_ALIASES[key]
    # Keep acronyms uppercase (e.g. SQL, NLP, ETL, GCP) and preserve mixed-case proper names.
    if cleaned.isupper() and len(cleaned) <= 6:
        return cleaned
    if cleaned.islower():
        return cleaned.title()
    return cleaned


_IDENTITY_QUERY_PARAMS = frozenset({"htidocid", "jk", "vjk", "jobid", "id", "gh_jid"})


def _norm_url(url: str) -> str:
    if not url:
        return ""
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/").lower()
    kept_params = [
        (k.lower(), v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() in _IDENTITY_QUERY_PARAMS
    ]
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def deduplicate_postings(postings: Iterable[JobPosting]) -> list[JobPosting]:
    """Remove duplicate postings by ID, canonical URL, and (title, company, location)."""
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_triples: set[tuple[str, str, str]] = set()
    deduped: list[JobPosting] = []

    for p in postings:
        pid = p.posting_id.strip()
        if pid and pid in seen_ids:
            continue

        norm_url = _norm_url(p.redirect_url)
        if norm_url and norm_url in seen_urls:
            continue

        company_norm = re.sub(r"\s+", " ", p.company.strip().lower())
        title_norm = re.sub(r"\s+", " ", p.title.strip().lower())
        loc_norm = re.sub(r"\s+", " ", p.location.strip().lower())
        triple = (title_norm, company_norm, loc_norm)
        if company_norm and company_norm != "unknown" and triple in seen_triples:
            continue

        if pid:
            seen_ids.add(pid)
        if norm_url:
            seen_urls.add(norm_url)
        if company_norm and company_norm != "unknown":
            seen_triples.add(triple)
        deduped.append(p)

    return deduped


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on an already-sorted non-empty list."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = (n - 1) * pct
    low = int(pos)
    high = min(low + 1, n - 1)
    frac = pos - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac


def _convert_currency(amount: float, src_currency: str, dst_currency: str) -> tuple[float, str | None]:
    """Convert amount from src_currency to dst_currency using reference FX rates."""
    src = (src_currency or dst_currency).upper()
    dst = dst_currency.upper()
    if src == dst:
        return amount, None
    if src not in _FX_TO_USD or dst not in _FX_TO_USD:
        return amount, f"Skipped unsupported FX conversion {src}->{dst}; treated numerically as {dst}."
    usd_val = amount * _FX_TO_USD[src]
    converted = usd_val / _FX_TO_USD[dst]
    note = f"Converted {src} salaries to {dst} using reference FX (1 {src} = {_FX_TO_USD[src] / _FX_TO_USD[dst]:.4f} {dst})."
    return converted, note


def _annualize_amount(
    amount: float,
    period: str,
    currency: str,
) -> tuple[float, str | None]:
    """Normalize hourly/monthly/unknown pay rates to annual salary with sanity guards."""
    cur = currency.upper()
    if period == "hourly":
        if cur in _HOURLY_THRESHOLD_CURRENCIES and amount >= 500.0:
            return amount, f"Treated >=500 {cur} figure tagged 'hourly' as annual (implausible hourly rate)."
        if cur == "INR" and amount >= 15000.0:
            return amount, "Treated >=15,000 INR figure tagged 'hourly' as annual/monthly rather than hourly."
        return amount * 2080.0, "Normalized hourly pay to annual assuming 2,080 hours/year (40h × 52w)."
    if period == "monthly":
        if cur in _HOURLY_THRESHOLD_CURRENCIES and amount >= 35000.0:
            return amount, f"Treated >=35,000 {cur} figure tagged 'monthly' as annual."
        return amount * 12.0, "Normalized monthly pay to annual assuming 12 months/year."

    # Defensive heuristics when period is unknown OR obviously mislabeled (e.g. INR stipend/monthly < 150k).
    if cur in _HOURLY_THRESHOLD_CURRENCIES and 8.0 <= amount < 250.0:
        return amount * 2080.0, f"Inferred hourly rate (<250 {cur}) and annualized via ×2,080 hours."
    if cur == "INR" and 5000.0 <= amount < 150000.0:
        return amount * 12.0, "Inferred monthly INR pay (<150,000 INR) and annualized via ×12 months."
    return amount, None


def _parse_created_days_ago(created_at: str, now: datetime) -> int | None:
    if not created_at:
        return None
    try:
        iso = created_at.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = now - dt.astimezone(UTC)
        return max(0, delta.days)
    except ValueError:
        return None


def _confidence_for_volume(relevant_count: int) -> ConfidenceLevel:
    if relevant_count >= 25:
        return "High"
    if relevant_count >= 10:
        return "Medium"
    return "Low"


def _confidence_for_compensation(disclosed_count: int, disclosure_pct: float) -> ConfidenceLevel:
    if disclosed_count >= 12 and disclosure_pct >= 25.0:
        return "High"
    if disclosed_count >= 5 or (disclosed_count >= 12 and disclosure_pct < 25.0):
        return "Medium"
    return "Low"


def compute_market_metrics(
    raw_postings: list[JobPosting],
    deduped_postings: list[JobPosting],
    extractions: list[PostingExtraction],
    parsed_request: ParsedRequest,
    preferred_currency: str = "",
    settings: Settings | None = None,
    now_utc: datetime | None = None,
) -> MarketMetrics:
    """Compute exact, posting-traceable metrics from deduplicated postings and LLM extractions."""
    _ = settings or get_settings()
    now = now_utc or datetime.now(UTC)

    # Deduplicate fan-in extractions cleanly by posting_id (last write wins).
    extraction_by_id: dict[str, PostingExtraction] = {e.posting_id: e for e in extractions}

    relevant_pairs: list[tuple[JobPosting, PostingExtraction]] = []
    irrelevant_count = 0
    for posting in deduped_postings:
        ext = extraction_by_id.get(posting.posting_id)
        if ext is None:
            ext = PostingExtraction(posting_id=posting.posting_id, is_relevant=True)
        if ext.is_relevant:
            relevant_pairs.append((posting, ext))
        else:
            irrelevant_count += 1

    relevant_count = len(relevant_pairs)

    # Target currency priority: explicit request -> stored user preference -> country default.
    target_currency = (
        parsed_request.currency.strip().upper()
        or preferred_currency.strip().upper()
        or COUNTRY_DEFAULT_CURRENCY.get(parsed_request.country_code.lower(), "USD")
    )

    # Recency & employers
    recency = RecencyBreakdown()
    employer_counter: Counter[str] = Counter()
    skill_counter: Counter[str] = Counter()

    annual_midpoints: list[float] = []
    predicted_excluded = 0
    fx_assumptions: list[str] = []
    seen_assumptions: set[str] = set()

    def _add_assumption(note: str | None) -> None:
        if note and note not in seen_assumptions:
            seen_assumptions.add(note)
            fx_assumptions.append(note)

    for posting, ext in relevant_pairs:
        days_ago = _parse_created_days_ago(posting.created_at, now)
        if days_ago is None:
            recency.older_or_unknown += 1
        elif days_ago <= 7:
            recency.last_7_days += 1
        elif days_ago <= 14:
            recency.last_14_days += 1
        elif days_ago <= 30:
            recency.last_30_days += 1
        else:
            recency.older_or_unknown += 1

        company = posting.company.strip()
        if company and company.lower() != "unknown":
            employer_counter[company] += 1

        # Count each canonicalized skill AT MOST ONCE per posting.
        canonical_skills_in_posting: set[str] = set()
        for raw_skill in ext.skills:
            canon = canonicalize_skill(raw_skill)
            if canon:
                canonical_skills_in_posting.add(canon)
        for skill in canonical_skills_in_posting:
            skill_counter[skill] += 1

        # Compensation: prefer real (non-predicted) API salary; fallback to JD-extracted salary.
        raw_min: float | None = None
        raw_max: float | None = None
        src_period = "unknown"
        src_currency = ""

        has_api_salary = posting.salary_min is not None or posting.salary_max is not None
        if has_api_salary and not posting.salary_is_predicted:
            raw_min = posting.salary_min
            raw_max = posting.salary_max
            # Preserve explicit structured API pay periods (e.g. SerpApi "a month" / "an hour") over LLM guesses.
            src_period = posting.salary_period if posting.salary_period != "unknown" else ext.parsed_salary_period
            src_currency = posting.salary_currency or ext.parsed_salary_currency or COUNTRY_DEFAULT_CURRENCY.get(
                posting.country_code, target_currency
            )
        elif ext.parsed_salary_min is not None or ext.parsed_salary_max is not None:
            raw_min = ext.parsed_salary_min
            raw_max = ext.parsed_salary_max
            src_period = ext.parsed_salary_period
            src_currency = ext.parsed_salary_currency or COUNTRY_DEFAULT_CURRENCY.get(
                posting.country_code, target_currency
            )
        elif has_api_salary and posting.salary_is_predicted:
            predicted_excluded += 1

        if raw_min is not None or raw_max is not None:
            bounds = [v for v in (raw_min, raw_max) if v is not None and v > 0]
            if bounds:
                midpoint = sum(bounds) / len(bounds)
                annual_amt, period_note = _annualize_amount(midpoint, src_period, src_currency or target_currency)
                _add_assumption(period_note)
                converted_amt, fx_note = _convert_currency(annual_amt, src_currency or target_currency, target_currency)
                _add_assumption(fx_note)
                annual_midpoints.append(round(converted_amt, 2))

    if predicted_excluded > 0:
        _add_assumption(
            f"Excluded {predicted_excluded} posting(s) with Adzuna ML-predicted salaries from employer-disclosed pay statistics."
        )

    disclosed_count = len(annual_midpoints)
    disclosure_pct = round((disclosed_count / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0

    salary_min_obs: float | None = None
    salary_p25: float | None = None
    salary_med: float | None = None
    salary_p75: float | None = None
    salary_max_obs: float | None = None

    if annual_midpoints:
        sorted_sal = sorted(annual_midpoints)
        salary_min_obs = round(sorted_sal[0], 0)
        salary_p25 = round(_percentile(sorted_sal, 0.25), 0)
        salary_med = round(float(median(sorted_sal)), 0)
        salary_p75 = round(_percentile(sorted_sal, 0.75), 0)
        salary_max_obs = round(sorted_sal[-1], 0)

    top_employers = [
        EmployerCount(company=name, posting_count=cnt)
        for name, cnt in employer_counter.most_common(8)
    ]

    top_skills = [
        SkillCount(
            skill=name,
            posting_count=cnt,
            share_pct=round((cnt / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0,
        )
        for name, cnt in skill_counter.most_common(15)
    ]

    vol_conf = _confidence_for_volume(relevant_count)
    comp_conf = _confidence_for_compensation(disclosed_count, disclosure_pct)
    thresholds_note = (
        "Confidence thresholds: Volume/Skills High >=25 relevant postings, Medium 10-24, Low <10; "
        "Compensation High >=12 disclosed salaries & >=25% disclosure rate, Medium 5-11 (or >=12 with <25% disclosure), Low <5."
    )

    return MarketMetrics(
        total_raw_fetched=len(raw_postings),
        total_deduped=len(deduped_postings),
        relevant_postings=relevant_count,
        filtered_out_irrelevant=irrelevant_count,
        recency=recency,
        top_employers=top_employers,
        target_currency=target_currency,
        target_period="annual",
        disclosed_salary_count=disclosed_count,
        salary_disclosure_pct=disclosure_pct,
        predicted_salary_excluded_count=predicted_excluded,
        salary_min_observed=salary_min_obs,
        salary_p25=salary_p25,
        salary_median=salary_med,
        salary_p75=salary_p75,
        salary_max_observed=salary_max_obs,
        fx_assumptions=fx_assumptions,
        top_skills=top_skills,
        volume_confidence=vol_conf,
        compensation_confidence=comp_conf,
        skills_confidence=vol_conf,
        confidence_thresholds_note=thresholds_note,
    )
