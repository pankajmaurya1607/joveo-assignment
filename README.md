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
    plan -->|default| fetch[fetch_postings: bound Adzuna tool + dedupe]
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
- **Bound `@tool` + Multi-Provider Jobs Backend:** [`make_unified_search_jobs_tool`](src/talent_scout/tools/job_search.py) exposes the jobs search API as a LangChain `@tool(response_format="content_and_artifact")` bound via `bind_tools`. It supports **SerpApi Google Jobs** (`250` free searches/month, instant key, full job descriptions — [`serpapi_jobs.py`](src/talent_scout/tools/serpapi_jobs.py)) and **Adzuna** ([`adzuna.py`](src/talent_scout/tools/adzuna.py)), with automatic fallback to SerpApi if Adzuna hits `429` rate/quota limits. The LLM sees lightweight JSON summaries while full postings flow via tool artifacts.
- **Confidence Thresholds:**
  - **Volume & Skills:** `High` (≥ 25 relevant postings), `Medium` (10–24), `Low` (< 10).
  - **Compensation:** `High` (≥ 12 employer-disclosed salaries and ≥ 25% disclosure rate), `Medium` (5–11 disclosed, or ≥ 12 with < 25% disclosure), `Low` (< 5 disclosed). Adzuna ML-predicted salaries (`salary_is_predicted=1`) are excluded from employer-disclosed compensation statistics.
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
- A Jobs API key (choose either):
  - **SerpApi (Recommended — instant activation, 250 free searches/mo):** `SERPAPI_API_KEY` from <https://serpapi.com/> (`engine=google_jobs`)
  - **Adzuna:** `ADZUNA_APP_ID` + `ADZUNA_APP_KEY` from <https://developer.adzuna.com/>

### 2. Install & Configure
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# Edit .env and add your LLM key + SERPAPI_API_KEY (or ADZUNA_APP_ID / ADZUNA_APP_KEY)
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
│   │   ├── adzuna.py        # Retrying Adzuna v1 client + @tool
│   │   ├── serpapi_jobs.py  # SerpApi Google Jobs client + salary/recency parsers
│   │   └── job_search.py    # Unified @tool supporting SerpApi, Adzuna & fallback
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
1. **Provider Trade-offs (SerpApi vs Adzuna):** Adzuna returns ~500-character description snippets (and new accounts start on a 25-call pending-activation tier), while SerpApi Google Jobs returns full descriptions but paginates ~10 postings per search call (250 free calls/month).
2. **In-Memory Persistence:** By default, `MemorySaver` and `InMemoryStore` reset on server restart; swapping in `SqliteSaver`/`PostgresSaver` and `PostgresStore` is straightforward for production persistence.
3. **Static Reference FX Rates:** Multi-currency normalization uses a documented static FX lookup table rather than live daily FX feeds.
4. **Quota & Regional Coverage:** Publisher coverage and salary disclosure rates vary significantly by country and role.
