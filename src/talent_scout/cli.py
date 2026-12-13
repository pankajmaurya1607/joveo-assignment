"""Rich interactive CLI for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from talent_scout.graph import build_scout_graph

console = Console()


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    return value if isinstance(value, dict) else {"raw": value}


def _prompt_clarification(payload: dict[str, Any]) -> dict[str, str]:
    reasons = payload.get("ambiguity_reasons") or []
    questions = payload.get("questions") or []
    lines = ["[bold yellow]Clarification Needed[/bold yellow]"]
    if reasons:
        lines.append("Reasons: " + "; ".join(reasons))
    console.print(Panel("\n".join(lines), title="Step 2 · Human-in-the-Loop Pause"))

    answers: dict[str, str] = {}
    for idx, q in enumerate(questions, start=1):
        ans = Prompt.ask(f"[cyan]Q{idx}[/cyan] {q}", default="")
        answers[q] = ans
    return answers


def _prompt_plan_review(payload: dict[str, Any]) -> dict[str, Any]:
    plan = payload.get("search_plan") or {}
    console.print(
        Panel(
            json.dumps(plan, indent=2),
            title="Step 3 · Optional Search Plan Approval Pause",
            subtitle="Press Enter to accept or edit fields",
        )
    )
    edit = Prompt.ask("Modify search plan? (y/N)", default="n").strip().lower()
    if edit not in {"y", "yes"}:
        return {"approved": True}

    variants_raw = Prompt.ask(
        "Title variants (comma-separated)",
        default=", ".join(plan.get("title_variants") or []),
    )
    location = Prompt.ask("Location (blank for country-wide)", default=plan.get("location") or "")
    country = Prompt.ask("Country code", default=plan.get("country_code") or "us")
    days = Prompt.ask("Max days old", default=str(plan.get("max_days_old") or 30))
    target = Prompt.ask("Target postings", default=str(plan.get("target_postings") or 50))
    return {
        "title_variants": [v.strip() for v in variants_raw.split(",") if v.strip()],
        "location": location.strip(),
        "country_code": country.strip(),
        "max_days_old": days.strip(),
        "target_postings": target.strip(),
    }


def run_interactive(
    request_text: str,
    *,
    user_id: str = "default_user",
    thread_id: str | None = None,
    require_plan_approval: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the Talent Market Scout graph interactively, handling HITL pauses."""
    graph = build_scout_graph()
    tid = thread_id or f"scout-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": tid, "user_id": user_id}}

    console.print(f"[dim]Running Talent Market Scout (thread={tid}, user={user_id})...[/dim]")
    result: dict[str, Any] = graph.invoke(
        {
            "user_id": user_id,
            "raw_request": request_text,
            "require_plan_approval": require_plan_approval,
        },
        config=config,
    )

    while True:
        payload = _extract_interrupt_payload(result)
        if payload is None:
            break
        itype = payload.get("type")
        if itype == "clarification":
            resume_data = _prompt_clarification(payload)
        elif itype == "plan_review":
            resume_data = _prompt_plan_review(payload)
        else:
            raw = Prompt.ask(f"Input required ({payload.get('message', itype)})")
            resume_data = raw

        result = graph.invoke(Command(resume=resume_data), config=config)

    md = result.get("brief_markdown") or ""
    if md:
        console.print()
        console.print(Markdown(md))

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "brief.json").write_text(result.get("brief_json") or "{}", encoding="utf-8")
        (output_dir / "brief.md").write_text(md, encoding="utf-8")
        qa = [t.model_dump() for t in (result.get("clarification_qa") or [])]
        trace = {
            "thread_id": tid,
            "raw_request": request_text,
            "clarification_qa": qa,
            "search_plan": result.get("search_plan").model_dump() if result.get("search_plan") else None,
            "retry_count": result.get("retry_count", 0),
            "broaden_history": result.get("broaden_history", []),
            "tool_call_log": result.get("tool_call_log", []),
            "errors": result.get("errors", []),
        }
        (output_dir / "run_trace.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
        console.print(f"[green]Saved outputs to {output_dir}[/green]")

    return result


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Joveo Talent Market Scout Agent CLI")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run the scout agent for a hiring request.")
    run_p.add_argument("request", nargs="?", default="", help="Hiring request (e.g. 'Data Analyst, Bangalore').")
    run_p.add_argument("--user-id", default="default_user", help="User ID for LangGraph Store long-term memory.")
    run_p.add_argument("--thread-id", default="", help="Optional thread ID for checkpointer resumption.")
    run_p.add_argument(
        "--review-plan",
        action="store_true",
        help="Enable optional second HITL pause to approve/edit the search plan.",
    )
    run_p.add_argument("--output-dir", default="", help="Directory to write brief.json, brief.md, and run_trace.json.")

    sub.add_parser("mermaid", help="Print the compiled LangGraph Mermaid diagram.")

    serve_p = sub.add_parser("serve", help="Launch the FastAPI minimal web UI.")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "mermaid":
        print(build_scout_graph().get_graph().draw_mermaid())
        return

    if args.command == "serve":
        import uvicorn

        uvicorn.run("talent_scout.web:app", host=args.host, port=args.port, reload=False)
        return

    req_text = getattr(args, "request", "").strip()
    if not req_text:
        req_text = Prompt.ask("Enter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas')")

    out_dir = Path(args.output_dir).expanduser() if getattr(args, "output_dir", "") else None
    run_interactive(
        req_text,
        user_id=getattr(args, "user_id", "default_user"),
        thread_id=getattr(args, "thread_id", "") or None,
        require_plan_approval=getattr(args, "review_plan", False),
        output_dir=out_dir,
    )


if __name__ == "__main__":
    main()
