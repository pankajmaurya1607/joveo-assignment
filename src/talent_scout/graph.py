"""LangGraph StateGraph definition for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field

from talent_scout.analysis.aggregator import compute_market_metrics, deduplicate_postings
from talent_scout.analysis.extractor import analyze_posting_batch
from talent_scout.config import Settings, get_settings
from talent_scout.llm import build_structured_runnable, get_chat_model
from talent_scout.prompts import (
    BRIEF_WRITER_SYSTEM,
    FETCH_TOOL_AGENT_SYSTEM,
    INTAKE_CLARITY_SYSTEM,
    SEARCH_PLAN_SYSTEM,
)
from talent_scout.renderer import brief_to_json, brief_to_markdown
from talent_scout.schemas import (
    ClarificationTurn,
    ClarityAssessment,
    JobPosting,
    MarketBrief,
    MarketMetrics,
    ParsedRequest,
    RunNotes,
    SearchPlan,
)
from talent_scout.state import BatchWorkerInput, ScoutState
from talent_scout.tools.adzuna import AdzunaClient
from talent_scout.tools.job_search import make_unified_search_jobs_tool
from talent_scout.tools.serpapi_jobs import SerpApiJobsClient

logger = logging.getLogger(__name__)


class _BroadenedTitles(BaseModel):
    """Helper schema when broadening title variants on retry."""

    title_variants: list[str] = Field(min_length=1, max_length=5)
    rationale: str = ""


def _read_user_prefs(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    if store is None or not user_id:
        return {}
    try:
        item = store.get(("user_preferences", user_id), "scout_prefs")
        return dict(item.value) if item and isinstance(item.value, dict) else {}
    except Exception as exc:  # pragma: no cover - defensive store read
        logger.warning("Failed to read Store preferences: %s", exc)
        return {}


def _write_user_prefs(store: BaseStore | None, user_id: str, parsed: ParsedRequest | None) -> dict[str, Any]:
    if store is None or not user_id or parsed is None:
        return {}
    existing = _read_user_prefs(store, user_id)
    updated = dict(existing)
    if parsed.currency.strip():
        updated["preferred_currency"] = parsed.currency.strip().upper()
    if parsed.country_code.strip():
        updated["default_country"] = parsed.country_code.strip().lower()
    if parsed.work_mode != "unspecified":
        updated["preferred_work_mode"] = parsed.work_mode
    try:
        store.put(("user_preferences", user_id), "scout_prefs", updated)
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to write Store preferences: %s", exc)
    return updated


def _normalize_resume_answers(resume_payload: Any, questions: list[str]) -> list[ClarificationTurn]:
    """Accept dict, list, or plain string from Command(resume=...) cleanly."""
    if not questions:
        return []

    if isinstance(resume_payload, dict):
        if "answers" in resume_payload and isinstance(resume_payload["answers"], list):
            ans_list = [str(a).strip() for a in resume_payload["answers"]]
            return [
                ClarificationTurn(
                    question=q,
                    answer=ans_list[i] if i < len(ans_list) and ans_list[i] else "(no answer provided)",
                )
                for i, q in enumerate(questions)
            ]
        turns: list[ClarificationTurn] = []
        for i, q in enumerate(questions):
            ans = (
                resume_payload.get(q)
                or resume_payload.get(str(i))
                or resume_payload.get(f"q{i + 1}")
                or ""
            )
            turns.append(ClarificationTurn(question=q, answer=str(ans).strip() or "(no answer provided)"))
        return turns

    if isinstance(resume_payload, list):
        return [
            ClarificationTurn(
                question=q,
                answer=str(resume_payload[i]).strip() if i < len(resume_payload) and str(resume_payload[i]).strip() else "(no answer provided)",
            )
            for i, q in enumerate(questions)
        ]

    single = str(resume_payload or "").strip() or "(no answer provided)"
    if len(questions) == 1:
        return [ClarificationTurn(question=questions[0], answer=single)]
    return [ClarificationTurn(question=q, answer=single if i == 0 else "(see combined answer above)") for i, q in enumerate(questions)]


_ALLOWED_CHECKPOINT_MODULES: list[tuple[str, str]] = [
    ("talent_scout.schemas", "ParsedRequest"),
    ("talent_scout.schemas", "ClarityAssessment"),
    ("talent_scout.schemas", "ClarificationTurn"),
    ("talent_scout.schemas", "SearchPlan"),
    ("talent_scout.schemas", "JobPosting"),
    ("talent_scout.schemas", "PostingExtraction"),
    ("talent_scout.schemas", "EmployerCount"),
    ("talent_scout.schemas", "SkillCount"),
    ("talent_scout.schemas", "RecencyBreakdown"),
    ("talent_scout.schemas", "MarketMetrics"),
    ("talent_scout.schemas", "MarketInsight"),
    ("talent_scout.schemas", "MarketRecommendations"),
    ("talent_scout.schemas", "HiringOutlook"),
    ("talent_scout.schemas", "RunNotes"),
    ("talent_scout.schemas", "MarketBrief"),
]


def build_scout_graph(
    *,
    settings: Settings | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    adzuna_client: AdzunaClient | None = None,
    serpapi_client: SerpApiJobsClient | None = None,
    search_tool: BaseTool | None = None,
    clarity_llm: Any = None,
    clarify_parse_llm: Any = None,
    plan_llm: Any = None,
    fetch_llm: BaseChatModel | None = None,
    batch_llm: Any = None,
    brief_llm: Any = None,
):
    """Compile the Talent Market Scout StateGraph with optional dependency injection for testing."""
    cfg = settings or get_settings()
    active_checkpointer = (
        checkpointer
        if checkpointer is not None
        else MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_CHECKPOINT_MODULES))
    )
    active_store = store if store is not None else InMemoryStore()
    active_tool = search_tool or make_unified_search_jobs_tool(
        settings=cfg,
        adzuna_client=adzuna_client,
        serpapi_client=serpapi_client,
    )

    def _get_clarity_runnable():
        return clarity_llm or build_structured_runnable(ClarityAssessment, settings=cfg, temperature=0.0)

    def _get_parsed_req_runnable():
        return clarify_parse_llm or build_structured_runnable(ParsedRequest, settings=cfg, temperature=0.0)

    def _get_plan_runnable():
        return plan_llm or build_structured_runnable(SearchPlan, settings=cfg, temperature=0.0)

    def _get_fetch_model():
        model = fetch_llm or get_chat_model(settings=cfg, temperature=0.0)
        return model.bind_tools([active_tool])

    def _get_brief_runnable():
        return brief_llm or build_structured_runnable(MarketBrief, settings=cfg, temperature=0.1)

    # ------------------------------------------------------------------
    # Node 1: Intake & Clarity Assessment
    # ------------------------------------------------------------------
    def intake_node(state: ScoutState, config: RunnableConfig, *, store: BaseStore) -> dict[str, Any]:
        user_id = state.get("user_id") or (config.get("configurable", {}).get("user_id") or "default_user")
        prefs = _read_user_prefs(store, user_id)
        raw_request = (state.get("raw_request") or "").strip()
        new_errors: list[str] = []

        prompt_lines = [f"Hiring request: {raw_request or '(empty)'}"]
        if prefs:
            prompt_lines.append(f"Stored user preferences from prior runs: {json.dumps(prefs)}")

        try:
            assessment: ClarityAssessment = _get_clarity_runnable().invoke(
                [
                    SystemMessage(content=INTAKE_CLARITY_SYSTEM),
                    HumanMessage(content="\n".join(prompt_lines)),
                ]
            )
        except Exception as exc:
            logger.warning("Intake clarity assessment failed; using safe fallback: %s", exc)
            new_errors.append(f"Intake LLM fallback triggered: {exc}")
            assessment = ClarityAssessment(
                parsed_request=ParsedRequest(
                    role=raw_request or "Software Engineer",
                    location="",
                    country_code=prefs.get("default_country", cfg.adzuna_default_country),
                    currency=prefs.get("preferred_currency", ""),
                ),
                is_clear=bool(raw_request),
                ambiguity_reasons=["Could not parse request automatically."] if not raw_request else [],
                clarifying_questions=(
                    ["What job role and target location should I scout?"] if not raw_request else []
                ),
                default_assumptions=["Used raw hiring request directly as search query."],
            )

        parsed = assessment.parsed_request
        if not parsed.currency and prefs.get("preferred_currency"):
            parsed = parsed.model_copy(update={"currency": prefs["preferred_currency"]})

        if assessment.is_clear:
            prefs = _write_user_prefs(store, user_id, parsed)

        return {
            "user_id": user_id,
            "user_preferences": prefs,
            "parsed_request": parsed,
            "clarity_decision": assessment,
            "clarification_qa": list(state.get("clarification_qa") or []),
            "retry_count": 0,
            "broaden_history": [],
            "raw_postings": [],
            "deduped_postings": [],
            "tool_call_log": [],
            "errors": new_errors,
        }

    # ------------------------------------------------------------------
    # Routing Decision #1: Clarify vs Skip
    # ------------------------------------------------------------------
    def route_after_intake(state: ScoutState) -> Literal["clarify", "plan_search"]:
        decision = state.get("clarity_decision")
        if decision is not None and not decision.is_clear and decision.clarifying_questions:
            return "clarify"
        return "plan_search"

    # ------------------------------------------------------------------
    # Node 2: Step 2 HITL Pause (interrupt + Command(resume=...))
    # ------------------------------------------------------------------
    def clarify_node(state: ScoutState, *, store: BaseStore) -> dict[str, Any]:
        decision = state.get("clarity_decision")
        questions = decision.clarifying_questions if decision else ["Please specify the role and location."]
        assumptions = decision.default_assumptions if decision else []
        parsed_before = state.get("parsed_request") or ParsedRequest(role=state.get("raw_request") or "Role")

        resume_value = interrupt(
            {
                "type": "clarification",
                "message": "Your hiring request needs quick clarification before searching live postings.",
                "ambiguity_reasons": decision.ambiguity_reasons if decision else [],
                "questions": questions,
                "default_assumptions": assumptions,
            }
        )

        qa_turns = _normalize_resume_answers(resume_value, questions)
        qa_text = "\n".join(f"- Q: {t.question}\n  A: {t.answer}" for t in qa_turns)
        new_errors: list[str] = []

        refine_prompt = (
            f"Original hiring request: {state.get('raw_request', '')}\n"
            f"Initial parsed request: {parsed_before.model_dump_json()}\n"
            f"Clarifying Q&A:\n{qa_text}\n"
            f"Default assumptions if user answer is vague or empty: {assumptions}\n\n"
            "Produce an updated, concrete ParsedRequest combining the original request and user answers. "
            "If an answer is vague (e.g. 'anything', 'whatever', '(no answer provided)'), pick a sensible concrete default "
            "and note the assumption in `notes`."
        )

        try:
            updated_parsed: ParsedRequest = _get_parsed_req_runnable().invoke(
                [
                    SystemMessage(
                        content=(
                            "Refine a ParsedRequest using clarifying answers. "
                            "Resolve any vague answer to a practical concrete default and explain the assumption in `notes`."
                        )
                    ),
                    HumanMessage(content=refine_prompt),
                ]
            )
        except Exception as exc:
            logger.warning("Clarification parse LLM failed; applying simple merge: %s", exc)
            new_errors.append(f"Clarification refinement fallback triggered: {exc}")
            combined_answers = " | ".join(t.answer for t in qa_turns if t.answer != "(no answer provided)")
            updated_parsed = parsed_before.model_copy(
                update={
                    "notes": f"{parsed_before.notes} Clarified: {combined_answers}".strip(),
                }
            )

        user_id = state.get("user_id") or "default_user"
        prefs = _write_user_prefs(store, user_id, updated_parsed)
        if not updated_parsed.currency and prefs.get("preferred_currency"):
            updated_parsed = updated_parsed.model_copy(update={"currency": prefs["preferred_currency"]})

        return {
            "parsed_request": updated_parsed,
            "clarification_qa": qa_turns,
            "user_preferences": prefs,
            "errors": new_errors,
        }

    # ------------------------------------------------------------------
    # Node 3a: Plan the Search
    # ------------------------------------------------------------------
    def plan_search_node(state: ScoutState) -> dict[str, Any]:
        parsed = state.get("parsed_request") or ParsedRequest(
            role=state.get("raw_request") or "Software Engineer",
            country_code=cfg.adzuna_default_country,
        )
        qa_turns = state.get("clarification_qa") or []
        qa_summary = "\n".join(f"Q: {t.question} -> A: {t.answer}" for t in qa_turns) or "None"
        new_errors: list[str] = []

        try:
            plan: SearchPlan = _get_plan_runnable().invoke(
                [
                    SystemMessage(content=SEARCH_PLAN_SYSTEM),
                    HumanMessage(
                        content=(
                            f"Parsed request:\n{parsed.model_dump_json(indent=2)}\n\n"
                            f"Clarification Q&A:\n{qa_summary}\n"
                            f"Configured target_postings={cfg.target_postings}."
                        )
                    ),
                ]
            )
        except Exception as exc:
            logger.warning("Search plan LLM failed; using deterministic search plan: %s", exc)
            new_errors.append(f"Search plan fallback triggered: {exc}")
            plan = SearchPlan(
                title_variants=[parsed.role],
                location="" if parsed.work_mode == "remote" else parsed.location,
                country_code=AdzunaClient.normalize_country(parsed.country_code or cfg.adzuna_default_country),
                max_days_old=30,
                target_postings=cfg.target_postings,
                rationale="Fallback deterministic search plan from parsed request.",
            )

        plan = plan.model_copy(
            update={
                "country_code": AdzunaClient.normalize_country(plan.country_code),
                "target_postings": min(plan.target_postings, cfg.max_postings_cap),
            }
        )
        return {"search_plan": plan, "plan_approved": False, "errors": new_errors}

    # ------------------------------------------------------------------
    # Optional Second HITL Pause: Approve or Edit Search Plan
    # ------------------------------------------------------------------
    def route_after_plan(state: ScoutState) -> Literal["review_plan", "fetch_postings"]:
        need_review = state.get("require_plan_approval")
        if need_review is None:
            need_review = cfg.require_plan_approval
        return "review_plan" if need_review else "fetch_postings"

    def review_plan_node(state: ScoutState) -> dict[str, Any]:
        plan = state.get("search_plan")
        assert plan is not None
        resume_payload = interrupt(
            {
                "type": "plan_review",
                "message": "Review or edit the search plan before querying the live jobs API.",
                "search_plan": plan.model_dump(),
            }
        )
        updated_plan = plan
        if isinstance(resume_payload, dict):
            edits: dict[str, Any] = {}
            if isinstance(resume_payload.get("title_variants"), list) and resume_payload["title_variants"]:
                edits["title_variants"] = [str(t).strip() for t in resume_payload["title_variants"] if str(t).strip()][:5]
            if "location" in resume_payload:
                edits["location"] = str(resume_payload["location"]).strip()
            if resume_payload.get("country_code"):
                edits["country_code"] = AdzunaClient.normalize_country(str(resume_payload["country_code"]))
            if "max_days_old" in resume_payload:
                try:
                    edits["max_days_old"] = max(1, min(180, int(resume_payload["max_days_old"])))
                except (TypeError, ValueError):
                    pass
            if "target_postings" in resume_payload:
                try:
                    edits["target_postings"] = max(10, min(cfg.max_postings_cap, int(resume_payload["target_postings"])))
                except (TypeError, ValueError):
                    pass
            if edits:
                updated_plan = plan.model_copy(update=edits)

        return {"search_plan": updated_plan, "plan_approved": True}

    # ------------------------------------------------------------------
    # Node 3b: Fetch Postings via Bound @tool + Deduplicate
    # ------------------------------------------------------------------
    def fetch_postings_node(state: ScoutState) -> dict[str, Any]:
        plan = state.get("search_plan") or SearchPlan(
            title_variants=[state.get("raw_request") or "Software Engineer"],
            country_code=cfg.adzuna_default_country,
            target_postings=cfg.target_postings,
        )
        existing_raw = list(state.get("raw_postings") or [])
        tool_log = list(state.get("tool_call_log") or [])
        new_errors: list[str] = []

        model_with_tools = _get_fetch_model()
        messages: list[Any] = [
            SystemMessage(content=FETCH_TOOL_AGENT_SYSTEM),
            HumanMessage(
                content=(
                    f"Search plan:\n{plan.model_dump_json(indent=2)}\n\n"
                    f"Already executed queries (do NOT repeat identical queries):\n"
                    f"{json.dumps(tool_log[-15:])}\n\n"
                    f"Current raw postings collected so far: {len(existing_raw)}. "
                    f"Maximum total cap: {cfg.max_postings_cap}."
                )
            ),
        ]

        newly_fetched: list[JobPosting] = []
        max_tool_turns = 4
        for turn in range(max_tool_turns):
            try:
                ai_msg = model_with_tools.invoke(messages)
            except Exception as exc:
                logger.warning("Fetch tool-calling LLM failed on turn %d: %s", turn, exc)
                new_errors.append(f"Tool-calling model error: {exc}")
                break

            messages.append(ai_msg)
            tool_calls = getattr(ai_msg, "tool_calls", None) or []

            # Safety fallback if model emitted zero tool calls before fetching anything for current plan.
            ran_synthetic_fallback = False
            if not tool_calls and turn == 0 and not newly_fetched:
                fallback_args = {
                    "query": plan.title_variants[0],
                    "location": plan.location,
                    "country": plan.country_code,
                    "max_days_old": plan.max_days_old,
                    "results_per_page": min(50, plan.target_postings),
                    "page": 1,
                }
                tool_calls = [
                    {"name": active_tool.name, "args": fallback_args, "id": "fallback_call_1", "type": "tool_call"}
                ]
                tool_log.append(f"Model omitted tool call; ran fallback search: {fallback_args}")
                ran_synthetic_fallback = True

            if not tool_calls:
                break

            stop_fetching = ran_synthetic_fallback
            for tc in tool_calls:
                args = tc.get("args") or {}
                call_sig = (
                    f"{args.get('query', '')} | where={args.get('location', '')} | "
                    f"country={args.get('country', plan.country_code)} | days={args.get('max_days_old', plan.max_days_old)} | "
                    f"p={args.get('page', 1)}"
                )
                tool_msg: ToolMessage = active_tool.invoke(tc)
                messages.append(tool_msg)
                tool_log.append(call_sig)

                artifact = getattr(tool_msg, "artifact", None) or []
                for item in artifact:
                    newly_fetched.append(JobPosting.model_validate(item))

                try:
                    summary_json = json.loads(str(tool_msg.content))
                    if not summary_json.get("ok", True):
                        err_text = summary_json.get("error", "Unknown jobs API error")
                        new_errors.append(f"Jobs API error ({call_sig}): {err_text}")
                        if not summary_json.get("retryable", False) and summary_json.get("status_code") in (401, 403):
                            stop_fetching = True
                except ValueError:
                    pass

                if len(existing_raw) + len(newly_fetched) >= cfg.max_postings_cap:
                    stop_fetching = True
                    break

            combined_deduped = deduplicate_postings(existing_raw + newly_fetched)
            if stop_fetching or len(combined_deduped) >= plan.target_postings:
                break

        all_raw = (existing_raw + newly_fetched)[: cfg.max_postings_cap]
        deduped = deduplicate_postings(all_raw)
        return {
            "raw_postings": all_raw,
            "deduped_postings": deduped,
            "tool_call_log": tool_log,
            "errors": new_errors,
        }

    # ------------------------------------------------------------------
    # Routing Decision #2: Enough Postings vs Broaden (max 2 retries) -> Send()
    # ------------------------------------------------------------------
    def route_after_fetch(state: ScoutState) -> str | list[Send]:
        deduped = state.get("deduped_postings") or []
        retries = int(state.get("retry_count") or 0)
        errors = state.get("errors") or []

        # If auth failed permanently, don't burn retries; proceed cleanly with run notes.
        auth_failed = any("authentication failed" in e.lower() or "credentials missing" in e.lower() for e in errors)

        if len(deduped) < cfg.min_relevant_postings and retries < cfg.max_search_retries and not auth_failed:
            return "broaden_search"

        if not deduped:
            return "aggregate_metrics"

        parsed = state.get("parsed_request") or ParsedRequest(role=state.get("raw_request") or "Role")
        batch_size = max(5, cfg.batch_size)
        batches = [deduped[i : i + batch_size] for i in range(0, len(deduped), batch_size)]
        total_batches = len(batches)
        return [
            Send(
                "analyze_batch",
                BatchWorkerInput(
                    batch_index=idx,
                    total_batches=total_batches,
                    parsed_request=parsed,
                    postings=chunk,
                ),
            )
            for idx, chunk in enumerate(batches)
        ]

    # ------------------------------------------------------------------
    # Node 3c: Broaden Search (Retry 1 & Retry 2)
    # ------------------------------------------------------------------
    def broaden_search_node(state: ScoutState) -> dict[str, Any]:
        retries = int(state.get("retry_count") or 0) + 1
        plan = state.get("search_plan") or SearchPlan(
            title_variants=[state.get("raw_request") or "Engineer"],
            country_code=cfg.adzuna_default_country,
        )
        parsed = state.get("parsed_request") or ParsedRequest(role=plan.title_variants[0])
        history = list(state.get("broaden_history") or [])

        new_variants = list(plan.title_variants)
        new_location = plan.location
        new_days = min(180, max(plan.max_days_old * 2, 60 if retries == 1 else 90))

        if retries == 1:
            # Broaden title variants using LLM (or deterministic seniority strip on fallback)
            try:
                broadened: _BroadenedTitles = build_structured_runnable(
                    _BroadenedTitles, settings=cfg, temperature=0.2
                ).invoke(
                    [
                        SystemMessage(
                            content=(
                                "Suggest 2-4 broader job title search variants (dropping restrictive modifiers or using "
                                "higher-volume market synonyms) to find more matching postings."
                            )
                        ),
                        HumanMessage(
                            content=f"Role: {parsed.role}\nCurrent variants: {plan.title_variants}\nLocation: {plan.location}"
                        ),
                    ]
                )
                merged = list(dict.fromkeys([*plan.title_variants, *broadened.title_variants]))
                new_variants = merged[:5]
            except Exception:
                stripped = parsed.role
                for prefix in ("senior ", "sr. ", "sr ", "staff ", "principal ", "lead ", "junior ", "jr "):
                    if stripped.lower().startswith(prefix):
                        stripped = stripped[len(prefix) :].strip()
                if stripped and stripped not in new_variants:
                    new_variants.append(stripped)
            step_desc = (
                f"Retry {retries}: expanded title variants to {new_variants} and widened lookback to {new_days} days."
            )
        else:
            # Retry 2: widen location scope to metro/region/country-wide if city was restrictive.
            if "," in plan.location:
                new_location = plan.location.split(",")[-1].strip()
                loc_note = f"widened location '{plan.location}' -> '{new_location}'"
            elif plan.location:
                new_location = ""
                loc_note = f"widened location '{plan.location}' -> country-wide ({plan.country_code.upper()})"
            else:
                loc_note = f"kept country-wide ({plan.country_code.upper()})"
            step_desc = f"Retry {retries}: {loc_note} and extended lookback to {new_days} days."

        history.append(step_desc)
        updated_plan = plan.model_copy(
            update={
                "title_variants": new_variants,
                "location": new_location,
                "max_days_old": new_days,
            }
        )
        return {
            "search_plan": updated_plan,
            "retry_count": retries,
            "broaden_history": history,
        }

    # ------------------------------------------------------------------
    # Node 4a: Parallel Batch Analysis Worker (invoked via Send API)
    # ------------------------------------------------------------------
    def analyze_batch_node(worker_input: BatchWorkerInput) -> dict[str, Any]:
        extractions, warning = analyze_posting_batch(
            parsed_request=worker_input["parsed_request"],
            postings=worker_input["postings"],
            settings=cfg,
            structured_llm=batch_llm,
        )
        update: dict[str, Any] = {"batch_extractions": extractions}
        if warning:
            update["errors"] = [f"Batch {worker_input['batch_index'] + 1}/{worker_input['total_batches']}: {warning}"]
        return update

    # ------------------------------------------------------------------
    # Node 4b: Deterministic Metrics Aggregation
    # ------------------------------------------------------------------
    def aggregate_metrics_node(state: ScoutState) -> dict[str, Any]:
        parsed = state.get("parsed_request") or ParsedRequest(
            role=state.get("raw_request") or "Unknown Role",
            country_code=cfg.adzuna_default_country,
        )
        prefs = state.get("user_preferences") or {}
        metrics = compute_market_metrics(
            raw_postings=list(state.get("raw_postings") or []),
            deduped_postings=list(state.get("deduped_postings") or []),
            extractions=list(state.get("batch_extractions") or []),
            parsed_request=parsed,
            preferred_currency=str(prefs.get("preferred_currency") or ""),
            settings=cfg,
        )
        return {"market_metrics": metrics}

    # ------------------------------------------------------------------
    # Node 5: Structured Brief Writer (Pydantic + JSON + Markdown)
    # ------------------------------------------------------------------
    def write_brief_node(state: ScoutState, *, store: BaseStore) -> dict[str, Any]:
        parsed = state.get("parsed_request") or ParsedRequest(role=state.get("raw_request") or "Unknown Role")
        metrics: MarketMetrics = state["market_metrics"]  # type: ignore[index]
        qa_turns = list(state.get("clarification_qa") or [])
        broaden_history = list(state.get("broaden_history") or [])
        retries = int(state.get("retry_count") or 0)
        prior_errors = list(dict.fromkeys(state.get("errors") or []))
        new_errors: list[str] = []

        assumptions: list[str] = [metrics.confidence_thresholds_note, *metrics.fx_assumptions]
        if parsed.notes:
            assumptions.append(f"Intake notes: {parsed.notes}")
        if retries >= cfg.max_search_retries and metrics.relevant_postings < cfg.min_relevant_postings:
            assumptions.append(
                f"Low-volume market: found {metrics.relevant_postings} relevant postings even after {retries} broadening retries."
            )
        if prior_errors:
            assumptions.extend(prior_errors[:5])

        run_notes_obj = RunNotes(
            clarifying_questions_asked=qa_turns,
            postings_fetched_raw=metrics.total_raw_fetched,
            postings_after_dedupe=metrics.total_deduped,
            postings_analysed_relevant=metrics.relevant_postings,
            search_retries=retries,
            broadening_steps=broaden_history,
            assumptions=assumptions,
        )

        location_display = parsed.location or parsed.country_code.upper()
        if parsed.work_mode == "remote" and "remote" not in location_display.lower():
            location_display = f"{location_display} (Remote)".strip()

        try:
            brief: MarketBrief = _get_brief_runnable().invoke(
                [
                    SystemMessage(content=BRIEF_WRITER_SYSTEM),
                    HumanMessage(
                        content=(
                            f"Role: {parsed.role}\n"
                            f"Location: {location_display}\n"
                            f"Seniority: {parsed.seniority}\n\n"
                            f"Verified MarketMetrics (DO NOT alter or invent numbers):\n"
                            f"{metrics.model_dump_json(indent=2)}\n\n"
                            f"Verified RunNotes:\n{run_notes_obj.model_dump_json(indent=2)}"
                        )
                    ),
                ]
            )
            # Enforce exact deterministic RunNotes & role/location integrity.
            brief = brief.model_copy(
                update={
                    "role": parsed.role,
                    "location": location_display,
                    "run_notes": run_notes_obj,
                }
            )
        except Exception as exc:
            logger.warning("Brief writer LLM failed; generating deterministic fallback brief: %s", exc)
            new_errors.append(f"Brief writer fallback triggered: {exc}")
            brief = _deterministic_fallback_brief(parsed.role, location_display, metrics, run_notes_obj)

        user_id = state.get("user_id") or "default_user"
        _write_user_prefs(
            store,
            user_id,
            parsed.model_copy(update={"currency": metrics.target_currency}),
        )

        return {
            "market_brief": brief,
            "brief_json": brief_to_json(brief),
            "brief_markdown": brief_to_markdown(brief, metrics),
            "errors": new_errors,
        }

    # ------------------------------------------------------------------
    # Assemble & Compile StateGraph
    # ------------------------------------------------------------------
    builder = StateGraph(ScoutState)
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("review_plan", review_plan_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyze_batch", analyze_batch_node)
    builder.add_node("aggregate_metrics", aggregate_metrics_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"review_plan": "review_plan", "fetch_postings": "fetch_postings"},
    )
    builder.add_edge("review_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "analyze_batch", "aggregate_metrics"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyze_batch", "aggregate_metrics")
    builder.add_edge("aggregate_metrics", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=active_checkpointer, store=active_store)


def _deterministic_fallback_brief(
    role: str,
    location: str,
    metrics: MarketMetrics,
    run_notes: RunNotes,
) -> MarketBrief:
    """Guaranteed valid Pydantic MarketBrief if brief-writer LLM fails after retries."""
    from talent_scout.schemas import HiringOutlook, MarketInsight, MarketRecommendations

    n = metrics.relevant_postings
    if n == 0:
        outlook_rating: Literal["Favourable", "Competitive", "Hard to fill"] = "Hard to fill"
        outlook_reason = f"No matching active postings were retrieved for {role} in {location}; market visibility is severely constrained."
        summary = (
            f"Live search returned 0 relevant postings for {role} in {location} after {run_notes.search_retries} search broadening "
            "attempts. This indicates either an ultra-niche role title, narrow geography, or an upstream API issue; see Run Notes."
        )
    elif n >= 30 and metrics.salary_disclosure_pct < 35.0:
        outlook_rating = "Competitive"
        outlook_reason = f"{n} active postings with only {metrics.salary_disclosure_pct:.0f}% pay transparency signal intense employer competition."
        summary = (
            f"Demand for {role} in {location} is active with {n} relevant postings analysed. "
            f"Compensation disclosure stands at {metrics.salary_disclosure_pct:.0f}%, making competitive pay and clear skill positioning important."
        )
    elif n >= 20:
        outlook_rating = "Favourable"
        outlook_reason = f"{n} relevant postings indicate healthy market liquidity across multiple active employers."
        summary = (
            f"The market for {role} in {location} shows {n} relevant postings analysed across {len(metrics.top_employers)} top employers. "
            f"Salary disclosure is {metrics.salary_disclosure_pct:.0f}% across the analysed sample."
        )
    else:
        outlook_rating = "Hard to fill"
        outlook_reason = f"Only {n} relevant postings found even after broadening, pointing to a thin or specialized talent pool."
        summary = (
            f"Supply/visibility for {role} in {location} appears limited with {n} relevant postings analysed. "
            "Employers should widen title variants and highlight core technical requirements."
        )

    pay_finding = (
        f"{metrics.disclosed_salary_count} of {n} postings ({metrics.salary_disclosure_pct:.1f}%) disclosed pay; "
        f"annualized median is {metrics.target_currency} {metrics.salary_median:,.0f} "
        f"(middle 50%: {metrics.salary_p25:,.0f}–{metrics.salary_p75:,.0f})."
        if metrics.disclosed_salary_count > 0 and metrics.salary_median is not None
        else f"0 of {n} postings disclosed employer salary figures (ML-predicted estimates excluded)."
    )
    top_emp = ", ".join(f"{e.company} ({e.posting_count})" for e in metrics.top_employers[:3]) or "varied employers"
    top_skills_list = [s.skill for s in metrics.top_skills[:6]] or [role]
    skills_finding = (
        "Most-requested skills: "
        + ", ".join(f"{s.skill} ({s.posting_count}/{n})" for s in metrics.top_skills[:5])
        if metrics.top_skills
        else "Insufficient job description detail to rank specific technical skills."
    )

    insights = [
        MarketInsight(
            category="demand",
            finding=f"Found {n} relevant postings (recent <=14d: {metrics.recency.last_7_days + metrics.recency.last_14_days}); top employers include {top_emp}.",
            confidence=metrics.volume_confidence,
            postings_count=n,
        ),
        MarketInsight(
            category="compensation",
            finding=pay_finding,
            confidence=metrics.compensation_confidence,
            postings_count=metrics.disclosed_salary_count,
        ),
        MarketInsight(
            category="skills",
            finding=skills_finding,
            confidence=metrics.skills_confidence,
            postings_count=n,
        ),
    ]

    sal_band = (
        f"{metrics.target_currency} {metrics.salary_p25:,.0f} – {metrics.salary_p75:,.0f} per year (median {metrics.salary_median:,.0f})"
        if metrics.disclosed_salary_count > 0 and metrics.salary_p25 is not None and metrics.salary_p75 is not None and metrics.salary_median is not None
        else "Insufficient disclosed salary data in retrieved postings; benchmark internally before publishing."
    )

    return MarketBrief(
        role=role,
        location=location,
        summary=summary,
        insights=insights,
        recommendations=MarketRecommendations(
            suggested_job_title=role,
            salary_band=sal_band,
            top_skills_to_lead_with=top_skills_list,
        ),
        hiring_outlook=HiringOutlook(rating=outlook_rating, reason=outlook_reason),
        run_notes=run_notes,
    )
