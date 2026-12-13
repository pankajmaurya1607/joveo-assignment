"""Tests for Adzuna HTTP client, retries, error handling, and LangChain @tool wrapper."""

from __future__ import annotations

import json

import httpx

from talent_scout.tools.adzuna import AdzunaClient, make_search_jobs_tool


def test_adzuna_search_parses_and_cleans_postings() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "/v1/api/jobs/in/search/1" in str(request.url)
        assert request.url.params["what"] == "Data Analyst"
        assert request.url.params["where"] == "Bangalore"
        return httpx.Response(
            200,
            json={
                "count": 42,
                "results": [
                    {
                        "id": "101",
                        "title": "<strong>Data Analyst</strong>",
                        "company": {"display_name": "Acme Corp"},
                        "location": {"display_name": "Bengaluru, Karnataka"},
                        "created": "2026-12-10T10:00:00Z",
                        "description": "<p>Requires SQL &amp; PostgreSQL.</p>",
                        "salary_min": 800000,
                        "salary_max": 1200000,
                        "salary_is_predicted": "0",
                        "redirect_url": "https://adzuna.in/land/ad/101?se=abc",
                    },
                    {
                        "id": "102",
                        "title": "Junior Analyst",
                        "company": {},
                        "location": {"display_name": "Bangalore"},
                        "salary_min": 500000,
                        "salary_max": 700000,
                        "salary_is_predicted": "1",
                    },
                ],
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(app_id="id", app_key="key", http_client=http_client, backoff_base_seconds=0.0)
    total, postings = client.search(query="Data Analyst", location="Bangalore", country="in")

    assert total == 42
    assert len(postings) == 2
    assert postings[0].title == "Data Analyst"
    assert postings[0].description == "Requires SQL & PostgreSQL."
    assert postings[0].salary_currency == "INR"
    assert postings[0].salary_is_predicted is False
    assert postings[1].company == "Unknown"
    assert postings[1].salary_is_predicted is True


def test_adzuna_retries_on_429_and_succeeds() -> None:
    attempts = {"n": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"count": 1, "results": [{"id": "99", "title": "Engineer"}]})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(app_id="id", app_key="key", http_client=http_client, max_retries=3, backoff_base_seconds=0.0)
    total, postings = client.search(query="Engineer", country="us")

    assert attempts["n"] == 3
    assert total == 1
    assert postings[0].posting_id == "99"


def test_adzuna_tool_returns_structured_error_without_crashing() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(app_id="bad", app_key="bad", http_client=http_client, max_retries=1, backoff_base_seconds=0.0)
    tool = make_search_jobs_tool(client)

    msg = tool.invoke(
        {
            "name": "search_adzuna_jobs",
            "args": {"query": "Data Analyst", "country": "in"},
            "id": "call_err",
            "type": "tool_call",
        }
    )
    payload = json.loads(msg.content)
    assert payload["ok"] is False
    assert payload["status_code"] == 401
    assert msg.artifact == []
