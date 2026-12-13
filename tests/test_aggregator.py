"""Tests for deduplication, skill canonicalization, salary normalization, and metric aggregation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from talent_scout.analysis.aggregator import (
    canonicalize_skill,
    compute_market_metrics,
    deduplicate_postings,
)
from talent_scout.schemas import JobPosting, ParsedRequest, PostingExtraction


def test_deduplicate_postings_by_id_url_and_triple() -> None:
    p1 = JobPosting(
        posting_id="1",
        title="Data Analyst",
        company="Acme",
        location="Bangalore",
        redirect_url="https://jobs.example.com/ad/1?se=foo",
    )
    p1_dup_id = JobPosting(posting_id="1", title="Data Analyst", company="Acme", location="Bangalore")
    p1_dup_url = JobPosting(
        posting_id="2",
        title="Data Analyst II",
        company="Other",
        location="Bangalore",
        redirect_url="https://jobs.example.com/ad/1?se=bar",
    )
    p1_dup_triple = JobPosting(
        posting_id="3",
        title=" data analyst ",
        company="ACME",
        location="bangalore",
        redirect_url="https://jobs.example.com/ad/3",
    )
    p2 = JobPosting(
        posting_id="4",
        title="BI Analyst",
        company="Beta",
        location="Bangalore",
        redirect_url="https://jobs.example.com/ad/4",
    )

    deduped = deduplicate_postings([p1, p1_dup_id, p1_dup_url, p1_dup_triple, p2])
    assert [p.posting_id for p in deduped] == ["1", "4"]


def test_deduplicate_preserves_distinct_google_jobs_htidocid_urls() -> None:
    g1 = JobPosting(
        posting_id="g1",
        title="Data Analyst",
        company="Company A",
        location="Bengaluru",
        redirect_url="https://www.google.com/search?ibp=htl;jobs&htidocid=AAA111&shmd=tracking1",
    )
    g2 = JobPosting(
        posting_id="g2",
        title="BI Analyst",
        company="Company B",
        location="Bengaluru",
        redirect_url="https://www.google.com/search?ibp=htl;jobs&htidocid=BBB222&shmd=tracking2",
    )
    g1_dup = JobPosting(
        posting_id="g1_alt",
        title="Data Analyst",
        company="Other Label",
        location="Bengaluru",
        redirect_url="https://www.google.com/search?ibp=htl;jobs&htidocid=AAA111&shmd=different_tracking",
    )

    deduped = deduplicate_postings([g1, g2, g1_dup])
    assert [p.posting_id for p in deduped] == ["g1", "g2"]


def test_skill_canonicalization_and_once_per_posting_counting() -> None:
    assert canonicalize_skill("postgres") == "PostgreSQL"
    assert canonicalize_skill("PostgreSQL") == "PostgreSQL"
    assert canonicalize_skill("powerbi") == "Power BI"
    assert canonicalize_skill("js") == "JavaScript"

    now = datetime(2026, 12, 13, tzinfo=UTC)
    postings = [
        JobPosting(posting_id="p1", title="Data Analyst", company="A", created_at=(now - timedelta(days=2)).isoformat()),
        JobPosting(posting_id="p2", title="Data Analyst", company="B", created_at=(now - timedelta(days=10)).isoformat()),
    ]
    extractions = [
        PostingExtraction(
            posting_id="p1",
            is_relevant=True,
            skills=["Postgres", "PostgreSQL", "psql", "SQL", "sql"],
        ),
        PostingExtraction(
            posting_id="p2",
            is_relevant=True,
            skills=["PostgreSQL", "Python"],
        ),
    ]
    metrics = compute_market_metrics(
        raw_postings=postings,
        deduped_postings=postings,
        extractions=extractions,
        parsed_request=ParsedRequest(role="Data Analyst", location="Bangalore", country_code="in"),
        now_utc=now,
    )

    skills_map = {s.skill: s.posting_count for s in metrics.top_skills}
    assert skills_map["PostgreSQL"] == 2
    assert skills_map["SQL"] == 1
    assert skills_map["Python"] == 1


def test_salary_normalization_hourly_predicted_exclusion_and_quartiles() -> None:
    now = datetime(2026, 12, 13, tzinfo=UTC)
    postings = [
        JobPosting(
            posting_id="1",
            title="Software Engineer",
            company="A",
            country_code="us",
            salary_min=100000,
            salary_max=120000,
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
        ),
        JobPosting(
            posting_id="2",
            title="Software Engineer",
            company="B",
            country_code="us",
            salary_min=50,
            salary_max=60,
            salary_currency="USD",
            salary_period="hourly",
            salary_is_predicted=False,
        ),
        JobPosting(
            posting_id="3",
            title="Software Engineer",
            company="C",
            country_code="us",
            salary_min=90000,
            salary_max=110000,
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=True,  # ML-predicted: must be excluded unless JD has real salary
        ),
        JobPosting(
            posting_id="4",
            title="Civil Engineer",
            company="D",
            country_code="us",
        ),
    ]
    extractions = [
        PostingExtraction(posting_id="1", is_relevant=True, skills=["Python"], parsed_salary_period="annual"),
        PostingExtraction(posting_id="2", is_relevant=True, skills=["Python"], parsed_salary_period="hourly"),
        PostingExtraction(posting_id="3", is_relevant=True, skills=["Go"]),
        PostingExtraction(posting_id="4", is_relevant=False, relevance_reason="Civil, not software"),
    ]

    metrics = compute_market_metrics(
        raw_postings=postings,
        deduped_postings=postings,
        extractions=extractions,
        parsed_request=ParsedRequest(role="Software Engineer", location="Austin, TX", country_code="us"),
        now_utc=now,
    )

    assert metrics.relevant_postings == 3
    assert metrics.filtered_out_irrelevant == 1
    assert metrics.disclosed_salary_count == 2
    assert metrics.predicted_salary_excluded_count == 1
    assert metrics.salary_disclosure_pct == 66.7
    # Posting 1 midpoint = 110,000; Posting 2 midpoint = 55 * 2080 = 114,400
    assert metrics.salary_median == 112200.0
    assert metrics.salary_p25 == 111100.0
    assert metrics.salary_p75 == 113300.0


def test_zero_disclosed_salaries_handled_gracefully() -> None:
    postings = [JobPosting(posting_id="1", title="Niche Role", company="X", country_code="us")]
    extractions = [PostingExtraction(posting_id="1", is_relevant=True, skills=["Rust"])]
    metrics = compute_market_metrics(
        raw_postings=postings,
        deduped_postings=postings,
        extractions=extractions,
        parsed_request=ParsedRequest(role="Niche Role", location="Smallville", country_code="us"),
    )
    assert metrics.disclosed_salary_count == 0
    assert metrics.salary_disclosure_pct == 0.0
    assert metrics.salary_median is None
    assert metrics.compensation_confidence == "Low"


def test_explicit_api_monthly_period_is_not_overridden_by_llm_annual_guess() -> None:
    postings = [
        JobPosting(
            posting_id="inr_mo",
            title="Data Analyst",
            company="Tech Co",
            country_code="in",
            salary_min=35000.0,
            salary_max=35000.0,
            salary_currency="INR",
            salary_period="monthly",
            salary_is_predicted=False,
        )
    ]
    # Even if LLM extraction guesses 'annual', explicit API 'monthly' must win -> 35000 * 12 = 420,000.
    extractions = [
        PostingExtraction(
            posting_id="inr_mo",
            is_relevant=True,
            skills=["SQL"],
            parsed_salary_period="annual",
        )
    ]
    metrics = compute_market_metrics(
        raw_postings=postings,
        deduped_postings=postings,
        extractions=extractions,
        parsed_request=ParsedRequest(role="Data Analyst", location="Bangalore", country_code="in"),
    )
    assert metrics.salary_median == 420000.0


def test_implausible_hourly_tag_on_annual_usd_salary_is_guarded() -> None:
    postings = [JobPosting(posting_id="usd_err", title="Backend Engineer", company="Co", country_code="us")]
    extractions = [
        PostingExtraction(
            posting_id="usd_err",
            is_relevant=True,
            skills=["Python"],
            parsed_salary_min=150800.0,
            parsed_salary_max=150800.0,
            parsed_salary_period="hourly",
            parsed_salary_currency="USD",
        )
    ]
    metrics = compute_market_metrics(
        raw_postings=postings,
        deduped_postings=postings,
        extractions=extractions,
        parsed_request=ParsedRequest(role="Backend Engineer", location="Austin, TX", country_code="us"),
    )
    assert metrics.salary_median == 150800.0
    assert any("Treated >=500 USD figure" in a for a in metrics.fx_assumptions)
