"""Format MarketBrief Pydantic outputs into clean JSON and client-ready Markdown."""

from __future__ import annotations

from talent_scout.schemas import MarketBrief, MarketMetrics


def brief_to_json(brief: MarketBrief) -> str:
    """Serialize MarketBrief cleanly to indented JSON."""
    return brief.model_dump_json(indent=2)


def _format_money(amount: float | None, currency: str) -> str:
    if amount is None:
        return "N/A"
    return f"{currency} {amount:,.0f}"


def brief_to_markdown(brief: MarketBrief, metrics: MarketMetrics | None = None) -> str:
    """Render a MarketBrief (and optional quantitative snapshot) to readable Markdown."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook.rating}` — {brief.hiring_outlook.reason}",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Key Market Insights",
    ]

    for ins in brief.insights:
        lines.append(
            f"- **[{ins.category.replace('_', ' ').title()}]** *(Confidence: **{ins.confidence}** · {ins.postings_count} postings)* — {ins.finding}"
        )

    if metrics is not None:
        lines.extend(
            [
                "",
                "## Quantitative Snapshot (Traceable to Analysed Postings)",
                (
                    f"- **Relevant postings analysed:** {metrics.relevant_postings} "
                    f"(from {metrics.total_raw_fetched} raw fetched, {metrics.total_deduped} after deduplication, "
                    f"{metrics.filtered_out_irrelevant} filtered as off-target)"
                ),
                (
                    f"- **Recency:** ≤7d: {metrics.recency.last_7_days} | "
                    f"8–14d: {metrics.recency.last_14_days} | "
                    f"15–30d: {metrics.recency.last_30_days} | "
                    f">30d/unknown: {metrics.recency.older_or_unknown}"
                ),
                (
                    f"- **Pay disclosure:** {metrics.disclosed_salary_count}/{metrics.relevant_postings} "
                    f"({metrics.salary_disclosure_pct:.1f}%) disclosed employer pay"
                ),
            ]
        )
        if metrics.disclosed_salary_count > 0:
            lines.append(
                f"- **Annualized Compensation ({metrics.target_currency}):** "
                f"Middle 50% (P25–P75): {_format_money(metrics.salary_p25, metrics.target_currency)} – "
                f"{_format_money(metrics.salary_p75, metrics.target_currency)} | "
                f"Median: {_format_money(metrics.salary_median, metrics.target_currency)} "
                f"(Observed range: {_format_money(metrics.salary_min_observed, metrics.target_currency)} – "
                f"{_format_money(metrics.salary_max_observed, metrics.target_currency)})"
            )
        if metrics.top_employers:
            emp_str = ", ".join(f"{e.company} ({e.posting_count})" for e in metrics.top_employers[:5])
            lines.append(f"- **Top hiring employers:** {emp_str}")
        if metrics.top_skills:
            skills_str = ", ".join(
                f"{s.skill} ({s.posting_count}/{metrics.relevant_postings}, {s.share_pct:.0f}%)"
                for s in metrics.top_skills[:8]
            )
            lines.append(f"- **Top skills (counted once/posting):** {skills_str}")

    lines.extend(
        [
            "",
            "## Recommendations for Job Description & Campaign",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills_to_lead_with)}",
            "",
            "## Run Notes & Methodology",
            (
                f"- **Postings Pipeline:** {brief.run_notes.postings_fetched_raw} raw → "
                f"{brief.run_notes.postings_after_dedupe} deduped → "
                f"{brief.run_notes.postings_analysed_relevant} relevant analysed "
                f"(search retries: {brief.run_notes.search_retries})"
            ),
        ]
    )

    if brief.run_notes.clarifying_questions_asked:
        lines.append("- **Clarifying Questions & User Answers:**")
        for turn in brief.run_notes.clarifying_questions_asked:
            lines.append(f"  - Q: {turn.question} → A: {turn.answer}")
    else:
        lines.append("- **Clarifying Questions:** None required (request was clear on intake).")

    if brief.run_notes.broadening_steps:
        lines.append("- **Search Broadening Steps:**")
        for step in brief.run_notes.broadening_steps:
            lines.append(f"  - {step}")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions & Notes:**")
        for assumption in brief.run_notes.assumptions:
            lines.append(f"  - {assumption}")

    return "\n".join(lines) + "\n"
