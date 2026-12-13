# Talent Market Scout Agent — Engineering Write-Up

## 1. Architecture & State Design

The agent is implemented as a deterministic-backbone **LangGraph `StateGraph`** ([`src/talent_scout/graph.py`](src/talent_scout/graph.py)) backed by a typed `ScoutState` `TypedDict` ([`src/talent_scout/state.py`](src/talent_scout/state.py)). Each stage owns well-scoped state fields so intermediate outputs are auditable and checkpoint-safe:

- **Intake & Routing (`intake` → `clarify` | `plan_search`):** `intake_node` loads long-term user preferences (such as preferred currency) from LangGraph `InMemoryStore` (`("user_preferences", user_id)`), parses the raw request into `ParsedRequest`, and emits a `ClarityAssessment`. A conditional edge (`route_after_intake`) routes ambiguous requests to `clarify` and well-specified requests directly to `plan_search`.
- **Search Planning, Gathering & Bounded Broadening (`plan_search` → `[review_plan]` → `fetch_postings` ↔ `broaden_search`):** `fetch_postings` binds a unified `@tool` (`response_format="content_and_artifact"`) supporting **SerpApi Google Jobs** (250 free searches/month, full JDs) and **Adzuna** (with automatic fallback to SerpApi on HTTP 429). Using `content_and_artifact` keeps tool-calling context compact (summaries only) while preserving full `JobPosting` objects in artifacts. After deduplicating by ID, URL, and `(title, company, location)`, `route_after_fetch` checks sufficiency against `MIN_RELEVANT_POSTINGS`, looping through `broaden_search` (widening title variants on retry 1, geography/lookback window on retry 2) **at most twice** before proceeding with whatever postings were gathered.
- **Parallel Map-Reduce & Hybrid Grounding (`Send` → `analyze_batch` → `aggregate_metrics` → `write_brief`):** To handle `>200` postings cleanly without exhausting context windows, `route_after_fetch` fans out batches (`<=25` postings) via LangGraph's `Send` API into `batch_extractions` (`Annotated[list[PostingExtraction], operator.add]`). A critical design decision was **splitting semantic extraction from math**: LLMs extract relevance, canonicalized skills, and salary clues per posting, while [`aggregator.py`](src/talent_scout/analysis/aggregator.py) computes deduplication, currency/period annualization, quartiles (P25, median, P75), pay disclosure %, and once-per-posting skill counts deterministically in Python. The final `write_brief` node generates a Pydantic-validated `MarketBrief` grounded strictly in `MarketMetrics`.

---

## 2. Human-in-the-Loop (HITL) Mechanics

The graph supports up to two `interrupt()` checkpoints persisted via `MemorySaver` (`configurable.thread_id`):

1. **Step 2 Clarification Pause (`clarify_node`):** Triggered only when `ClarityAssessment.is_clear` is `False` (e.g., `"Engineer, Texas"`). `interrupt()` emits 1–3 targeted questions and ambiguity reasons, suspending graph execution without wasting API calls. When the CLI or FastAPI UI submits `Command(resume=answers)`, LangGraph resumes directly inside `clarify_node` on the same thread, merges answers into `ParsedRequest` (resolving even vague replies like `"anything"` into explicit, logged assumptions), and updates user preferences in `InMemoryStore`.
2. **Optional Step 3 Plan Review Pause (`review_plan_node`):** Controlled by `require_plan_approval`, letting recruiters inspect or edit `title_variants`, `location`, `country_code`, `max_days_old`, and `target_postings` via `interrupt()` + `Command(resume=...)` before calling the external jobs API.

---

## 3. Honest Failure Modes

1. **Snippet-Truncated Descriptions:** Adzuna's search API returns truncated ~500-character description snippets rather than full JDs. Skill counts therefore reflect *prominently featured* skills near the top of postings and can undercount deeper requirements.
2. **Salary Period Ambiguity & Sparse Disclosure:** Employers frequently omit pay or mix hourly/monthly/annual figures without units in free text. While Adzuna ML-predicted salaries (`salary_is_predicted=1`) are explicitly excluded from disclosed-pay percentiles, heuristic annualization (e.g., treating `<250 USD` as hourly) can still misclassify atypical day rates or stipends.
3. **LLM Relevance & Skill Edge Cases:** Small batches can still miss subtle domain mismatches or novel skill aliases not yet in `_SKILL_ALIASES`; furthermore, if an LLM provider returns malformed JSON across all retries, the deterministic keyword fallback preserves pipeline stability at the cost of coarser relevance filtering.
4. **API Quotas & Regional Gaps:** Adzuna coverage varies sharply by country/city; small geographies can exhaust both broadening retries and yield low-confidence briefs.

---

## 4. What's Next

- **Durable Persistence:** Replace `MemorySaver`/`InMemoryStore` with `PostgresSaver` and `PostgresStore` so paused threads survive server restarts and team-wide preference memory persists across sessions.
- **Full-JD Enrichment & Multi-Source Tools:** Add secondary `@tool` integrations (e.g., Greenhouse/Lever public boards, USAJOBS) and selective JD fetching for richer skill recall.
- **Streaming Progress & Live FX:** Stream node-by-node LangGraph events via Server-Sent Events (SSE) in the web UI and integrate live exchange-rate feeds alongside O*NET/ESCO skill taxonomies.
