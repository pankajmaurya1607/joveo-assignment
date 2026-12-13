"""LLM-backed batch extraction with deterministic fallback on malformed responses."""

from __future__ import annotations

import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.config import Settings, get_settings
from talent_scout.llm import build_structured_runnable
from talent_scout.prompts import BATCH_EXTRACTION_SYSTEM
from talent_scout.schemas import BatchExtractionResult, JobPosting, ParsedRequest, PostingExtraction

logger = logging.getLogger(__name__)

# Lightweight deterministic skill vocabulary used ONLY as a safety fallback if all LLM retries fail.
_FALLBACK_SKILL_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"\bpython\b", "Python"),
    (r"\bsql\b", "SQL"),
    (r"\bpostgres(?:ql)?\b", "PostgreSQL"),
    (r"\bexcel\b", "Excel"),
    (r"\btableau\b", "Tableau"),
    (r"\bpower\s*bi\b", "Power BI"),
    (r"\baws\b", "AWS"),
    (r"\bazure\b", "Azure"),
    (r"\bgcp\b", "GCP"),
    (r"\bdocker\b", "Docker"),
    (r"\bkubernetes\b|\bk8s\b", "Kubernetes"),
    (r"\breact(?:\.js)?\b", "React"),
    (r"\btypescript\b", "TypeScript"),
    (r"\bjavascript\b", "JavaScript"),
    (r"\bspark\b", "Apache Spark"),
    (r"\bairflow\b", "Apache Airflow"),
    (r"\bsnowflake\b", "Snowflake"),
    (r"\blooker\b", "Looker"),
    (r"\br\b", "R"),
    (r"\bjava\b", "Java"),
    (r"\bgo(?:lang)?\b", "Go"),
)


def _fallback_extract_posting(posting: JobPosting) -> PostingExtraction:
    """Deterministic fallback extractor when LLM structured output fails completely."""
    text = f"{posting.title}\n{posting.description}"
    skills: list[str] = []
    for pattern, canonical in _FALLBACK_SKILL_KEYWORDS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            skills.append(canonical)
    return PostingExtraction(
        posting_id=posting.posting_id,
        is_relevant=True,
        skills=skills,
        parsed_salary_period=posting.salary_period,
        parsed_salary_currency=posting.salary_currency,
    )


def _format_batch_prompt(
    parsed_request: ParsedRequest,
    postings: list[JobPosting],
) -> tuple[str, dict[str, JobPosting]]:
    """Build compact prompt payload using short deterministic slot IDs (P1..PN) to prevent ID truncation."""
    lines = [
        f"Target role: {parsed_request.role}",
        f"Target location: {parsed_request.location or parsed_request.country_code}",
        f"Seniority: {parsed_request.seniority}",
        f"Work mode: {parsed_request.work_mode}",
        "",
        f"Analyze these {len(postings)} postings (return the exact short posting_id P1..P{len(postings)} for each):",
    ]
    slot_map: dict[str, JobPosting] = {}
    for idx, p in enumerate(postings, start=1):
        slot_id = f"P{idx}"
        slot_map[slot_id] = p
        sal_info = "none"
        if p.salary_min or p.salary_max:
            sal_info = (
                f"{p.salary_min}-{p.salary_max} {p.salary_currency} "
                f"period={p.salary_period} (predicted={p.salary_is_predicted})"
            )
        desc_snippet = (p.description or "")[:2500]
        lines.append(
            f"[{idx}] posting_id={slot_id} | title={p.title} | company={p.company} | "
            f"location={p.location} | api_salary={sal_info}\nDescription: {desc_snippet}\n"
        )
    return "\n".join(lines), slot_map


def analyze_posting_batch(
    parsed_request: ParsedRequest,
    postings: list[JobPosting],
    settings: Settings | None = None,
    structured_llm: object | None = None,
) -> tuple[list[PostingExtraction], str | None]:
    """Extract relevance, normalized skills, and salary clues for one batch of postings.

    Returns:
        (extractions, warning_message_or_none)
    """
    if not postings:
        return [], None

    cfg = settings or get_settings()
    runnable = structured_llm
    if runnable is None:
        runnable = build_structured_runnable(BatchExtractionResult, settings=cfg, temperature=0.0)
    elif isinstance(runnable, BaseChatModel):
        runnable = runnable.with_structured_output(BatchExtractionResult)

    prompt, slot_map = _format_batch_prompt(parsed_request, postings)
    messages = [
        SystemMessage(content=BATCH_EXTRACTION_SYSTEM),
        HumanMessage(content=prompt),
    ]

    try:
        result: BatchExtractionResult = runnable.invoke(messages)  # type: ignore[attr-defined]
        by_slot: dict[str, PostingExtraction] = {}
        for item in result.extractions:
            key = item.posting_id.strip()
            if key in slot_map:
                by_slot[key] = item.model_copy(update={"posting_id": slot_map[key].posting_id})

        ordered: list[PostingExtraction] = []
        missing_count = 0
        for slot_id, p in slot_map.items():
            if slot_id in by_slot:
                ordered.append(by_slot[slot_id])
            else:
                missing_count += 1
                ordered.append(_fallback_extract_posting(p))

        warning = (
            f"Batch extractor omitted {missing_count} posting(s); used keyword fallback for those rows."
            if missing_count
            else None
        )
        return ordered, warning
    except Exception as exc:
        logger.warning("Batch LLM extraction failed after retries; falling back to keyword extractor: %s", exc)
        return [_fallback_extract_posting(p) for p in postings], (
            f"Batch LLM extraction failed ({exc}); fell back to deterministic keyword extraction."
        )
