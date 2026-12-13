"""Typed LangGraph state schema for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from talent_scout.schemas import (
    ClarificationTurn,
    ClarityAssessment,
    JobPosting,
    MarketBrief,
    MarketMetrics,
    ParsedRequest,
    PostingExtraction,
    SearchPlan,
)


class ScoutState(TypedDict, total=False):
    """Explicit graph state passed between LangGraph nodes.

    Every field has a single clear responsibility so the full execution trace
    can be inspected, checkpointed, resumed after HITL interrupts, and audited.
    """

    # --- Request & Long-Term User Context ---
    user_id: str
    raw_request: str
    parsed_request: ParsedRequest | None
    user_preferences: dict[str, Any]

    # --- Step 2: Clarity Check & HITL Clarification ---
    clarity_decision: ClarityAssessment | None
    clarification_qa: list[ClarificationTurn]

    # --- Step 3: Search Planning, Optional Approval Pause & Gathering ---
    require_plan_approval: bool
    search_plan: SearchPlan | None
    plan_approved: bool
    retry_count: int
    broaden_history: list[str]
    raw_postings: list[JobPosting]
    deduped_postings: list[JobPosting]
    tool_call_log: list[str]

    # --- Step 4: Parallel Batch Extraction (Send API fan-in) & Deterministic Metrics ---
    batch_extractions: Annotated[list[PostingExtraction], operator.add]
    market_metrics: MarketMetrics | None

    # --- Step 5: Final Structured Output (JSON + Markdown) & Diagnostics ---
    market_brief: MarketBrief | None
    brief_json: str
    brief_markdown: str
    errors: Annotated[list[str], operator.add]


class BatchWorkerInput(TypedDict):
    """Isolated payload dispatched to each parallel analyze_batch worker via LangGraph Send."""

    batch_index: int
    total_batches: int
    parsed_request: ParsedRequest
    postings: list[JobPosting]
