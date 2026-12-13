"""Tests for SerpApi Google Jobs client, salary/recency parsing, pagination, and unified @tool fallback."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx

from talent_scout.config import Settings
from talent_scout.tools.adzuna import AdzunaClient
from talent_scout.tools.job_search import make_unified_search_jobs_tool
from talent_scout.tools.serpapi_jobs import (
    SerpApiJobsClient,
    parse_posted_at,
    parse_salary_text,
)


def test_parse_posted_at_handles_relative_ages() -> None:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    assert parse_posted_at("just posted", now).startswith("2026-12-13")
    assert parse_posted_at("3 days ago", now).startswith("2026-12-10")
    assert parse_posted_at("2 weeks ago", now).startswith("2026-11-29")
    assert parse_posted_at("1 month ago", now).startswith("2026-11-13")


def test_parse_salary_text_supports_usd_inr_and_periods() -> None:
    smin, smax, cur, per = parse_salary_text("$80K - $110K a year", "USD")
    assert (smin, smax, cur, per) == (80000.0, 110000.0, "USD", "annual")

    smin2, smax2, cur2, per2 = parse_salary_text("₹8L - ₹14L a year", "INR")
    assert (smin2, smax2, cur2, per2) == (800000.0, 1400000.0, "INR", "annual")

    smin3, smax3, cur3, per3 = parse_salary_text("$30–$45 an hour", "USD")
    assert (smin3, smax3, cur3, per3) == (30.0, 45.0, "USD", "hourly")


def test_serpapi_pagination_and_location_fallback() -> None:
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        if params.get("location") == "Bangalore" and "next_page_token" not in params:
            return httpx.Response(400, json={"error": "Unsupported `location` parameter: Bangalore"})
        if "next_page_token" not in params:
            return httpx.Response(
                200,
                json={
                    "jobs_results": [
                        {
                            "job_id": "s1",
                            "title": "Data Analyst",
                            "company_name": "Flipkart",
                            "location": "Bengaluru, Karnataka",
                            "description": "SQL, Python, Power BI",
                            "detected_extensions": {"posted_at": "2 days ago", "salary": "₹10L - ₹15L a year"},
                            "share_link": "https://google.com/jobs/1",
                        }
                    ],
                    "serpapi_pagination": {"next_page_token": "tok_p2"},
                },
            )
        return httpx.Response(
            200,
            json={
                "jobs_results": [
                    {
                        "job_id": "s2",
                        "title": "BI Analyst",
                        "company_name": "Swiggy",
                        "location": "Bengaluru, Karnataka",
                        "description": "PostgreSQL and Tableau",
                        "detected_extensions": {"posted_at": "5 days ago"},
                    }
                ]
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = SerpApiJobsClient(api_key="serp_test", http_client=http_client, backoff_base_seconds=0.0)
    total, postings = client.search(query="Data Analyst", location="Bangalore", country="in", results_per_page=20)

    assert total == 2
    assert len(postings) == 2
    assert postings[0].source == "serpapi_google_jobs"
    assert postings[0].salary_min == 1000000.0
    assert postings[0].salary_currency == "INR"
    assert postings[1].company == "Swiggy"
    assert any("Bangalore" in c.get("q", "") for c in calls)


def test_unified_tool_falls_back_from_adzuna_429_to_serpapi() -> None:
    def adzuna_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "0"})

    def serp_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "jobs_results": [
                    {
                        "job_id": "fb1",
                        "title": "Data Analyst",
                        "company_name": "Razorpay",
                        "location": "Bengaluru",
                        "description": "SQL and Python",
                        "detected_extensions": {"posted_at": "1 day ago"},
                    }
                ]
            },
        )

    adzuna = AdzunaClient(
        app_id="a",
        app_key="b",
        http_client=httpx.Client(transport=httpx.MockTransport(adzuna_handler)),
        max_retries=0,
        backoff_base_seconds=0.0,
    )
    serp = SerpApiJobsClient(
        api_key="serp_key",
        http_client=httpx.Client(transport=httpx.MockTransport(serp_handler)),
        backoff_base_seconds=0.0,
    )
    cfg = Settings(jobs_provider="adzuna", serpapi_api_key="serp_key", adzuna_app_id="a", adzuna_app_key="b")
    tool = make_unified_search_jobs_tool(settings=cfg, adzuna_client=adzuna, serpapi_client=serp)

    msg = tool.invoke(
        {
            "name": "search_adzuna_jobs",
            "args": {"query": "Data Analyst", "location": "Bangalore", "country": "in"},
            "id": "call_fb",
            "type": "tool_call",
        }
    )
    summary = json.loads(msg.content)
    assert summary["ok"] is True
    assert summary["provider"] == "serpapi_google_jobs"
    assert len(msg.artifact) == 1


def test_serpapi_no_results_returns_empty_without_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": "Google hasn't returned any results for this query."})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = SerpApiJobsClient(api_key="serp_test", http_client=http_client, backoff_base_seconds=0.0)
    total, postings = client.search(query="Ultra Niche Role", location="Tiny Town", country="us")
    assert total == 0
    assert postings == []


def test_serpapi_page2_no_results_keeps_page1_postings() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "next_page_token" in request.url.params:
            return httpx.Response(200, json={"error": "Google hasn't returned any results for this query."})
        return httpx.Response(
            200,
            json={
                "jobs_results": [
                    {
                        "job_id": "p1_only",
                        "title": "Data Analyst",
                        "company_name": "Zomato",
                        "location": "Bengaluru",
                        "description": "SQL, Python",
                    }
                ],
                "serpapi_pagination": {"next_page_token": "tok_empty_p2"},
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = SerpApiJobsClient(api_key="serp_test", http_client=http_client, backoff_base_seconds=0.0)
    total, postings = client.search(query="Data Analyst", location="Bangalore", country="in", results_per_page=20)
    assert total == 1
    assert len(postings) == 1
    assert postings[0].company == "Zomato"
