"""End-to-end LangGraph tests covering HITL pause/resume, broaden retries, >200 Send batching, Store, and Web UI."""

from __future__ import annotations

import json
from typing import Any

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from talent_scout.config import Settings
from talent_scout.graph import build_scout_graph
from talent_scout.schemas import (
    BatchExtractionResult,
    ClarityAssessment,
    HiringOutlook,
    MarketBrief,
    MarketInsight,
    MarketRecommendations,
    ParsedRequest,
    PostingExtraction,
    RunNotes,
    SearchPlan,
)
from talent_scout.tools.adzuna import AdzunaClient
from talent_scout.web import create_app


class _FakeRunnable:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def invoke(self, messages: Any) -> Any:
        return self._handler(messages)


class _FakeToolChatModel:
    """Simulates a tool-bound LLM emitting search_adzuna_jobs tool calls."""

    def __init__(self, calls_per_fetch: list[dict[str, Any]] | None = None) -> None:
        self._calls = calls_per_fetch or [
            {"query": "Data Analyst", "location": "Bangalore", "country": "in", "max_days_old": 30, "page": 1}
        ]

    def bind_tools(self, _tools: list[Any]) -> _FakeToolChatModel:
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        # On turn 0 (only System + Human), emit tool calls; on subsequent turns stop.
        if len(messages) == 2:
            tool_calls = [
                {"name": "search_adzuna_jobs", "args": args, "id": f"tc_{i}", "type": "tool_call"}
                for i, args in enumerate(self._calls)
            ]
            return AIMessage(content="", tool_calls=tool_calls)
        return AIMessage(content="Finished gathering job postings.")


def _make_mock_adzuna(count_per_call: int = 12, force_sparse_until_attempt: int = 0) -> AdzunaClient:
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        n = count_per_call
        if state["calls"] <= force_sparse_until_attempt:
            n = 2
        page = int(request.url.path.rsplit("/", 1)[-1])
        results = []
        for idx in range(n):
            uid = f"job-{state['calls']}-p{page}-{idx}"
            results.append(
                {
                    "id": uid,
                    "title": f"Data Analyst #{idx + 1}" if idx % 2 else "Senior Data Analyst",
                    "company": {"display_name": f"Employer {state['calls']}-{idx}"},
                    "location": {"display_name": "Bengaluru"},
                    "created": "2026-12-10T00:00:00Z",
                    "description": "Looking for SQL, Python, and PostgreSQL experience.",
                    "salary_min": 900000 + (idx * 10000),
                    "salary_max": 1200000 + (idx * 10000),
                    "salary_is_predicted": "0",
                    "redirect_url": f"https://adzuna.in/land/ad/{uid}",
                }
            )
        return httpx.Response(200, json={"count": n, "results": results})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return AdzunaClient(app_id="test", app_key="test", http_client=http_client, backoff_base_seconds=0.0)


def _fake_batch_llm(messages: Any) -> BatchExtractionResult:
    # Extract posting_id=... tokens from prompt
    text = messages[-1].content
    ids: list[str] = []
    for token in text.split():
        if token.startswith("posting_id="):
            ids.append(token.split("=", 1)[1])
    return BatchExtractionResult(
        extractions=[
            PostingExtraction(
                posting_id=pid,
                is_relevant=True,
                skills=["SQL", "Python", "Postgres"],
                parsed_salary_period="annual",
            )
            for pid in ids
        ]
    )


def _fake_brief_llm(messages: Any) -> MarketBrief:
    prompt_text = messages[-1].content
    # Parse metrics JSON snippet to guarantee exact numbers in test mock
    start = prompt_text.index("Verified MarketMetrics")
    json_start = prompt_text.index("{", start)
    run_notes_idx = prompt_text.index("Verified RunNotes:")
    metrics = json.loads(prompt_text[json_start:run_notes_idx].strip())
    n = metrics["relevant_postings"]
    return MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        summary=f"Market has {n} relevant postings analysed.",
        insights=[
            MarketInsight(
                category="demand",
                finding=f"Found {n} active relevant postings.",
                confidence=metrics["volume_confidence"],
                postings_count=n,
            ),
            MarketInsight(
                category="compensation",
                finding=f"{metrics['disclosed_salary_count']} postings disclosed pay.",
                confidence=metrics["compensation_confidence"],
                postings_count=metrics["disclosed_salary_count"],
            ),
            MarketInsight(
                category="skills",
                finding="SQL, Python, and PostgreSQL lead requirements.",
                confidence=metrics["skills_confidence"],
                postings_count=n,
            ),
        ],
        recommendations=MarketRecommendations(
            suggested_job_title="Data Analyst",
            salary_band=f"{metrics['target_currency']} {metrics.get('salary_p25', 0)}-{metrics.get('salary_p75', 0)}",
            top_skills_to_lead_with=["SQL", "Python", "PostgreSQL"],
        ),
        hiring_outlook=HiringOutlook(rating="Competitive", reason="Multiple employers hiring for identical stack."),
        run_notes=RunNotes(postings_analysed_relevant=n),
    )


def test_clear_request_skips_pause_and_completes() -> None:
    settings = Settings(min_relevant_postings=5, batch_size=10, adzuna_app_id="x", adzuna_app_key="y")
    graph = build_scout_graph(
        settings=settings,
        adzuna_client=_make_mock_adzuna(count_per_call=12),
        clarity_llm=_FakeRunnable(
            lambda _: ClarityAssessment(
                parsed_request=ParsedRequest(role="Data Analyst", location="Bangalore", country_code="in"),
                is_clear=True,
            )
        ),
        plan_llm=_FakeRunnable(
            lambda _: SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        ),
        fetch_llm=_FakeToolChatModel(),  # type: ignore[arg-type]
        batch_llm=_FakeRunnable(_fake_batch_llm),
        brief_llm=_FakeRunnable(_fake_brief_llm),
    )

    result = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "user_id": "u1"},
        config={"configurable": {"thread_id": "t-clear"}},
    )
    assert "__interrupt__" not in result
    assert result["market_metrics"].relevant_postings == 12
    assert result["market_brief"].hiring_outlook.rating == "Competitive"
    assert '"role": "Data Analyst"' in result["brief_json"]
    assert "# Talent Market Brief:" in result["brief_markdown"]


def test_ambiguous_request_pauses_resumes_and_remembers_currency_in_store() -> None:
    store = InMemoryStore()
    checkpointer = MemorySaver()
    settings = Settings(min_relevant_postings=5, batch_size=10, adzuna_app_id="x", adzuna_app_key="y")

    graph = build_scout_graph(
        settings=settings,
        checkpointer=checkpointer,
        store=store,
        adzuna_client=_make_mock_adzuna(count_per_call=10),
        clarity_llm=_FakeRunnable(
            lambda m: ClarityAssessment(
                parsed_request=ParsedRequest(role="Engineer", location="Texas", country_code="us"),
                is_clear="Engineer, Texas" not in m[-1].content,
                ambiguity_reasons=["'Engineer' is multi-discipline", "'Texas' could mean statewide or a city"],
                clarifying_questions=["Which engineering discipline?", "Statewide Texas or a specific city?"],
            )
        ),
        clarify_parse_llm=_FakeRunnable(
            lambda _: ParsedRequest(
                role="Software Engineer",
                location="Austin, TX",
                country_code="us",
                currency="INR",
                notes="User selected Software Engineer in Austin, TX and preferred INR display.",
            )
        ),
        plan_llm=_FakeRunnable(
            lambda _: SearchPlan(title_variants=["Software Engineer"], location="Austin, TX", country_code="us")
        ),
        fetch_llm=_FakeToolChatModel(
            [{"query": "Software Engineer", "location": "Austin, TX", "country": "us", "page": 1}]
        ),  # type: ignore[arg-type]
        batch_llm=_FakeRunnable(_fake_batch_llm),
        brief_llm=_FakeRunnable(_fake_brief_llm),
    )

    cfg = {"configurable": {"thread_id": "t-ambig", "user_id": "pankaj"}}
    paused = graph.invoke({"raw_request": "Engineer, Texas", "user_id": "pankaj"}, config=cfg)

    assert "__interrupt__" in paused
    intr = paused["__interrupt__"][0].value
    assert intr["type"] == "clarification"
    assert len(intr["questions"]) == 2

    resumed = graph.invoke(
        Command(resume={"Which engineering discipline?": "Software Engineer", "Statewide Texas or a specific city?": "Austin"}),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    assert len(resumed["clarification_qa"]) == 2
    assert resumed["market_metrics"].target_currency == "INR"

    # Verify LangGraph Store persisted INR preference across runs!
    pref = store.get(("user_preferences", "pankaj"), "scout_prefs")
    assert pref is not None
    assert pref.value["preferred_currency"] == "INR"


def test_broaden_retry_loop_caps_at_two_retries_and_continues() -> None:
    settings = Settings(
        _env_file=None,
        min_relevant_postings=15,
        max_search_retries=2,
        adzuna_app_id="x",
        adzuna_app_key="y",
    )
    # Return only 2 postings per fetch call -> triggers retry 1 and retry 2 -> stops at 2 retries (total <= 6)
    graph = build_scout_graph(
        settings=settings,
        adzuna_client=_make_mock_adzuna(count_per_call=2),
        clarity_llm=_FakeRunnable(
            lambda _: ClarityAssessment(
                parsed_request=ParsedRequest(role="Rust Kernel Developer", location="Smalltown", country_code="us"),
                is_clear=True,
            )
        ),
        plan_llm=_FakeRunnable(
            lambda _: SearchPlan(title_variants=["Rust Kernel Developer"], location="Smalltown", country_code="us")
        ),
        fetch_llm=_FakeToolChatModel(),  # type: ignore[arg-type]
        batch_llm=_FakeRunnable(_fake_batch_llm),
        brief_llm=_FakeRunnable(_fake_brief_llm),
    )

    result = graph.invoke(
        {"raw_request": "Rust Kernel Developer, Smalltown"},
        config={"configurable": {"thread_id": "t-retry"}},
    )
    assert result["retry_count"] == 2
    assert len(result["broaden_history"]) == 2
    assert result["market_brief"] is not None
    assert any("Low-volume market" in a for a in result["market_brief"].run_notes.assumptions)


def test_large_postings_over_200_fans_out_via_send_batches() -> None:
    batch_calls = {"count": 0}

    def counting_batch_llm(messages: Any) -> BatchExtractionResult:
        batch_calls["count"] += 1
        return _fake_batch_llm(messages)

    settings = Settings(min_relevant_postings=10, batch_size=50, target_postings=230, max_postings_cap=250, adzuna_app_id="x", adzuna_app_key="y")
    # 5 tool calls × 46 postings = 230 postings (> 200) -> 5 parallel Send batches of <=50!
    calls = [
        {"query": "Software Engineer", "location": "", "country": "us", "page": p, "results_per_page": 46}
        for p in range(1, 6)
    ]
    graph = build_scout_graph(
        settings=settings,
        adzuna_client=_make_mock_adzuna(count_per_call=46),
        clarity_llm=_FakeRunnable(
            lambda _: ClarityAssessment(
                parsed_request=ParsedRequest(role="Software Engineer", location="United States", country_code="us"),
                is_clear=True,
            )
        ),
        plan_llm=_FakeRunnable(
            lambda _: SearchPlan(title_variants=["Software Engineer"], location="", country_code="us", target_postings=230)
        ),
        fetch_llm=_FakeToolChatModel(calls),  # type: ignore[arg-type]
        batch_llm=_FakeRunnable(counting_batch_llm),
        brief_llm=_FakeRunnable(_fake_brief_llm),
    )

    result = graph.invoke(
        {"raw_request": "Software Engineer, United States"},
        config={"configurable": {"thread_id": "t-230"}},
    )
    assert result["market_metrics"].relevant_postings == 230
    assert batch_calls["count"] == 5


def test_optional_plan_review_pause_and_web_ui_flow() -> None:
    store = InMemoryStore()
    settings = Settings(min_relevant_postings=5, adzuna_app_id="x", adzuna_app_key="y")
    graph = build_scout_graph(
        settings=settings,
        store=store,
        adzuna_client=_make_mock_adzuna(count_per_call=10),
        clarity_llm=_FakeRunnable(
            lambda _: ClarityAssessment(
                parsed_request=ParsedRequest(role="Data Analyst", location="Bangalore", country_code="in"),
                is_clear=True,
            )
        ),
        plan_llm=_FakeRunnable(
            lambda _: SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        ),
        fetch_llm=_FakeToolChatModel(),  # type: ignore[arg-type]
        batch_llm=_FakeRunnable(_fake_batch_llm),
        brief_llm=_FakeRunnable(_fake_brief_llm),
    )

    client = TestClient(create_app(graph_instance=graph, store_instance=store))
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"

    start = client.post(
        "/api/runs",
        json={"request": "Data Analyst, Bangalore", "user_id": "web_tester", "require_plan_approval": True},
    )
    assert start.status_code == 200
    start_data = start.json()
    assert start_data["status"] == "interrupted"
    assert start_data["interrupt"]["type"] == "plan_review"

    tid = start_data["thread_id"]
    resumed = client.post(
        f"/api/runs/{tid}/resume",
        json={"payload": {"title_variants": ["Data Analyst", "BI Analyst"], "max_days_old": 45}},
    )
    assert resumed.status_code == 200
    res_data = resumed.json()
    assert res_data["status"] == "completed"
    assert res_data["brief"]["role"] == "Data Analyst"


def test_vague_clarification_answer_resolves_gracefully_without_looping() -> None:
    settings = Settings(min_relevant_postings=5, adzuna_app_id="x", adzuna_app_key="y")
    graph = build_scout_graph(
        settings=settings,
        adzuna_client=_make_mock_adzuna(count_per_call=10),
        clarity_llm=_FakeRunnable(
            lambda _: ClarityAssessment(
                parsed_request=ParsedRequest(role="Engineer", location="Texas", country_code="us"),
                is_clear=False,
                ambiguity_reasons=["Broad role"],
                clarifying_questions=["Which discipline?", "Which city?"],
                default_assumptions=["Default to Software Engineer statewide in Texas."],
            )
        ),
        clarify_parse_llm=_FakeRunnable(
            lambda _: ParsedRequest(
                role="Software Engineer",
                location="Texas",
                country_code="us",
                notes="User replied vaguely; defaulted to Software Engineer across Texas.",
            )
        ),
        plan_llm=_FakeRunnable(
            lambda _: SearchPlan(title_variants=["Software Engineer"], location="Texas", country_code="us")
        ),
        fetch_llm=_FakeToolChatModel(),  # type: ignore[arg-type]
        batch_llm=_FakeRunnable(_fake_batch_llm),
        brief_llm=_FakeRunnable(_fake_brief_llm),
    )

    cfg = {"configurable": {"thread_id": "t-vague"}}
    paused = graph.invoke({"raw_request": "Engineer, Texas"}, config=cfg)
    assert "__interrupt__" in paused

    resumed = graph.invoke(Command(resume="anything is fine"), config=cfg)
    assert "__interrupt__" not in resumed
    assert resumed["market_brief"] is not None
    assert any("defaulted to Software Engineer" in a for a in resumed["market_brief"].run_notes.assumptions)


def test_parallel_send_batches_emitting_warnings_do_not_conflict() -> None:
    def partial_batch_llm(messages: Any) -> BatchExtractionResult:
        # Omit one item per batch so EVERY parallel worker emits a warning into `errors`.
        text = messages[-1].content
        ids = [tok.split("=", 1)[1] for tok in text.split() if tok.startswith("posting_id=")]
        return BatchExtractionResult(
            extractions=[PostingExtraction(posting_id=pid, is_relevant=True, skills=["SQL"]) for pid in ids[:-1]]
        )

    settings = Settings(_env_file=None, min_relevant_postings=5, batch_size=5, adzuna_app_id="x", adzuna_app_key="y")
    graph = build_scout_graph(
        settings=settings,
        adzuna_client=_make_mock_adzuna(count_per_call=12),
        clarity_llm=_FakeRunnable(
            lambda _: ClarityAssessment(
                parsed_request=ParsedRequest(role="Data Analyst", location="Bangalore", country_code="in"),
                is_clear=True,
            )
        ),
        plan_llm=_FakeRunnable(
            lambda _: SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        ),
        fetch_llm=_FakeToolChatModel(),  # type: ignore[arg-type]
        batch_llm=_FakeRunnable(partial_batch_llm),
        brief_llm=_FakeRunnable(_fake_brief_llm),
    )

    result = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "t-par-err"}},
    )
    assert result["market_metrics"].relevant_postings == 12
    assert len(result["errors"]) == 3  # 12 postings / batch_size 5 -> 3 parallel batches each warning once

