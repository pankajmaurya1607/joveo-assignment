# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief — covering demand & volume, normalized compensation bands, top canonicalized skills, hiring outlook, and full traceability back to real job postings.

---

## Architecture Overview

The agent is structured as an explicit `StateGraph` ([`src/talent_scout/graph.py`](src/talent_scout/graph.py)) with a typed `ScoutState` schema ([`src/talent_scout/state.py`](src/talent_scout/state.py)), `MemorySaver` thread checkpointing, and `InMemoryStore` long-term user preference memory:

```mermaid
flowchart TD
    START([START]) --> intake[intake: parse request + load Store prefs]
    intake -->|ambiguous| clarify[clarify: interrupt 1-3 questions + Command resume]
    intake -->|clear| plan[plan_search: title variants, location, days, target]
    clarify --> plan
    plan -->|require_plan_approval=true| review[review_plan: interrupt approve/edit plan]
    plan -->|default| fetch[fetch_postings: bound SerpApi Google Jobs tool + dedupe]
    review --> fetch
    fetch -->|too few & retries < 2| broaden[broaden_search: widen titles/geo/days]
    broaden --> fetch
    fetch -->|enough or retries == 2| batches[Send fan-out: analyze_batch workers]
    batches --> aggregate[aggregate_metrics: deterministic stats + quartiles]
    aggregate --> write[write_brief: Pydantic MarketBrief JSON + Markdown]
    write --> END([END])
```

### Key Engineering Choices
- **Hybrid Map-Reduce for Traceable Numbers:** Parallel LLM workers (dispatched via LangGraph's `Send` API in batches of `<= 25` postings) perform semantic extraction (relevance filtering, canonical skill extraction, salary period/currency clues). Python's [`aggregator.py`](src/talent_scout/analysis/aggregator.py) then computes exact counts, recency buckets, employer rankings, pay disclosure %, median, and middle 50% (P25–P75) deterministically so no numbers are ever hallucinated.
- **Explicit HITL Pauses:**
  - **Step 2 Clarification:** Uses `interrupt()` + `Command(resume=...)` on the same `thread_id` via `MemorySaver` when a hiring request is ambiguous (e.g., `"Engineer, Texas"`), and skips directly to search planning when clear (e.g., `"Data Analyst, Bangalore"`).
  - **Optional Step 3 Plan Review:** Enabled via `--review-plan` or the Web UI checkbox (`require_plan_approval=True`), allowing a user to approve or edit title variants, location, lookback window, and target posting count before hitting the live jobs API.
- **Bound `@tool` + Resilient Google Jobs Client:** [`make_search_jobs_tool`](src/talent_scout/tools/serpapi_jobs.py) exposes **SerpApi Google Jobs** (`engine=google_jobs`) as a LangChain `@tool(response_format="content_and_artifact")` bound via `bind_tools`. The LLM sees lightweight JSON search summaries while full un-truncated job postings flow cleanly via tool artifacts, backed by `next_page_token` pagination and exponential-backoff retries on HTTP `429`/5xx/timeouts.
- **Confidence Thresholds:**
  - **Volume & Skills:** `High` (≥ 25 relevant postings), `Medium` (10–24), `Low` (< 10).
  - **Compensation:** `High` (≥ 12 employer-disclosed salaries and ≥ 25% disclosure rate), `Medium` (5–11 disclosed, or ≥ 12 with < 25% disclosure), `Low` (< 5 disclosed).
- **Good-to-Have & Stretch Features Included:**
  - Minimal FastAPI single-page Web UI handling both HITL pauses ([`src/talent_scout/web.py`](src/talent_scout/web.py))
  - Optional second HITL pause (`review_plan`)
  - Parallel batch analysis (`> 200` postings) using LangGraph `Send` API
  - Structured-output `.with_retry()` and optional fallback provider/model (`FALLBACK_LLM_PROVIDER`) plus deterministic keyword/brief fallbacks
  - Long-term user preference memory across threads via LangGraph `InMemoryStore` (e.g., remembering preferred currency per `user_id`)

---

## Setup

### 1. Prerequisites
- Python `3.11+`
- An LLM API key (**Gemini**, **OpenAI**, or **Anthropic**)
- A **SerpApi** key (`SERPAPI_API_KEY` from <https://serpapi.com/> — free tier: 250 searches/month, instant activation)

### 2. Install & Configure
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# Edit .env and add your LLM key + SERPAPI_API_KEY
```

---

## Running the Agent

### Interactive CLI
```bash
# Clear request (skips Step 2 clarification pause)
talent-scout run "Data Analyst, Bangalore" --output-dir samples/clear_run

# Ambiguous request (triggers Step 2 HITL pause)
talent-scout run "Engineer, Texas" --output-dir samples/ambiguous_run

# Enable optional Step 3 search-plan approval pause
talent-scout run "Senior Backend Engineer, Austin TX" --review-plan

# Inspect the compiled LangGraph Mermaid diagram
talent-scout mermaid
```

### Minimal Web UI
```bash
talent-scout serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

### Tests & Linting
```bash
pytest -v
ruff check src tests
```

---

## Repository Layout
```text
├── src/talent_scout/
│   ├── analysis/
│   │   ├── aggregator.py    # Dedupe, skill canonicalization, salary/FX normalization, P25/median/P75
│   │   └── extractor.py     # LLM batch extraction + deterministic fallback
│   ├── tools/
│   │   └── serpapi_jobs.py  # SerpApi Google Jobs client, @tool & salary/recency parsers
│   ├── cli.py               # Rich interactive CLI handling interrupt/resume
│   ├── config.py            # Pydantic Settings loaded from .env
│   ├── graph.py             # LangGraph StateGraph, conditional edges, Send, Store, MemorySaver
│   ├── llm.py               # Provider factory (Gemini/OpenAI/Anthropic) + retries/fallbacks
│   ├── prompts.py           # Centralized system prompts
│   ├── renderer.py          # MarketBrief -> JSON + readable Markdown
│   ├── schemas.py           # Pydantic models for intake, extraction, metrics, and MarketBrief
│   ├── state.py             # Typed ScoutState & BatchWorkerInput schemas
│   └── web.py               # FastAPI minimal workflow UI + REST API
├── samples/                 # Committed sample outputs (clear & ambiguous runs)
├── tests/                   # Unit + end-to-end mocked LangGraph/Web UI test suite
├── WRITEUP.md               # 1-page engineering write-up
├── .env.example
└── pyproject.toml
```

---

## Known Limitations
1. **Pagination & Monthly Quota:** SerpApi Google Jobs returns ~10 postings per search call (250 free searches/month), so each tool invocation caps pagination at up to 3 pages (`<= 30` postings).
2. **In-Memory Persistence:** By default, `MemorySaver` and `InMemoryStore` reset on server restart; swapping in `SqliteSaver`/`PostgresSaver` and `PostgresStore` is straightforward for production persistence.
3. **Static Reference FX Rates:** Multi-currency normalization uses a documented static FX lookup table rather than live daily FX feeds.
4. **Regional Disclosure Variance:** Pay disclosure rates vary significantly across countries and role types on Google Jobs.

## Cloud Deployment
This repository includes both a [`Dockerfile`](Dockerfile) and a [`render.yaml`](render.yaml) blueprint configured for single-instance deployment (`MemorySaver` requires stateful single-worker memory or a shared Postgres checkpointer). Set `GEMINI_API_KEY` (or your chosen LLM key) and `SERPAPI_API_KEY` in your host's environment variables.
