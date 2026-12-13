"""Minimal FastAPI web interface supporting LangGraph HITL pauses and brief inspection."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from talent_scout.config import get_settings
from talent_scout.graph import build_scout_graph


class StartRunRequest(BaseModel):
    """Payload to start a new market scout run."""

    request: str = Field(min_length=1, description="Hiring request, e.g. 'Data Analyst, Bangalore'.")
    user_id: str = Field(default="web_user", description="User identifier for LangGraph Store preferences.")
    require_plan_approval: bool = Field(
        default=False,
        description="Enable optional second HITL pause to approve or edit the search plan.",
    )


class ResumeRunRequest(BaseModel):
    """Payload passed to LangGraph Command(resume=...) on an interrupted thread."""

    payload: Any


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Talent Market Scout Agent</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-dark: #0284c7;
      --ok: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    .container { max-width: 960px; margin: 2rem auto; padding: 0 1.25rem; }
    h1 { font-size: 1.75rem; margin-bottom: 0.25rem; }
    .subtitle { color: var(--muted); margin-top: 0; margin-bottom: 1.5rem; font-size: 0.95rem; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 1.25rem 1.5rem; margin-bottom: 1.25rem;
    }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 0.35rem; }
    input[type="text"], input[type="number"], textarea {
      width: 100%; background: #0f172a; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 0.65rem 0.85rem; font-size: 0.95rem; margin-bottom: 0.85rem;
    }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    .checkbox-row { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 1rem; color: var(--muted); font-size: 0.9rem; }
    button {
      background: var(--accent); color: #082f49; border: none; border-radius: 8px;
      padding: 0.65rem 1.25rem; font-weight: 600; font-size: 0.95rem; cursor: pointer;
    }
    button:hover { background: #7dd3fc; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    button.secondary { background: transparent; color: var(--text); border: 1px solid var(--border); }
    .badge {
      display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px;
      font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
    }
    .High, .Favourable { background: rgba(34, 197, 94, 0.18); color: #86efac; }
    .Medium, .Competitive { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
    .Low, .Hard { background: rgba(239, 68, 68, 0.18); color: #fca5a5; }
    .grid-metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.75rem; margin: 1rem 0; }
    .metric-box { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 0.75rem; }
    .metric-val { font-size: 1.15rem; font-weight: 700; color: var(--accent); }
    .metric-lbl { font-size: 0.78rem; color: var(--muted); }
    pre {
      background: #0f172a; border: 1px solid var(--border); border-radius: 8px;
      padding: 1rem; overflow-x: auto; font-size: 0.82rem; color: #cbd5e1;
    }
    .hidden { display: none; }
    .status { font-size: 0.9rem; color: var(--accent); margin-top: 0.5rem; }
    .error { color: #fca5a5; font-size: 0.9rem; margin-top: 0.5rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Talent Market Scout Agent</h1>
    <p class="subtitle">Human-in-the-loop LangGraph agent turning hiring requests into evidence-backed market briefs.</p>

    <div class="card">
      <label for="requestInput">Hiring Request</label>
      <input id="requestInput" type="text" placeholder="e.g., Data Analyst, Bangalore  OR  Engineer, Texas" />
      <div class="row">
        <div>
          <label for="userIdInput">User ID (LangGraph Store Memory)</label>
          <input id="userIdInput" type="text" value="web_user" />
        </div>
        <div style="display:flex; align-items:flex-end; padding-bottom: 0.85rem;">
          <div class="checkbox-row" style="margin:0;">
            <input id="planApprovalChk" type="checkbox" />
            <label for="planApprovalChk" style="margin:0;">Pause to approve/edit search plan before fetching</label>
          </div>
        </div>
      </div>
      <div style="display:flex; gap:0.75rem; align-items:center;">
        <button id="startBtn" onclick="startRun()">Scout Market</button>
        <button class="secondary" onclick="document.getElementById('requestInput').value='Data Analyst, Bangalore'">Try Clear Example</button>
        <button class="secondary" onclick="document.getElementById('requestInput').value='Engineer, Texas'">Try Ambiguous Example</button>
      </div>
      <div id="statusMsg" class="status"></div>
      <div id="errorMsg" class="error"></div>
    </div>

    <div id="clarifyCard" class="card hidden">
      <h2 style="margin-top:0;">Clarification Needed (Step 2 HITL Pause)</h2>
      <p id="clarifyReason" class="subtitle"></p>
      <div id="clarifyFields"></div>
      <button id="resumeClarifyBtn" onclick="resumeClarify()">Resume Agent</button>
    </div>

    <div id="planCard" class="card hidden">
      <h2 style="margin-top:0;">Approve or Edit Search Plan (Step 3 HITL Pause)</h2>
      <label>Title Variants (comma-separated)</label>
      <input id="planTitles" type="text" />
      <div class="row">
        <div>
          <label>Location</label>
          <input id="planLocation" type="text" />
        </div>
        <div>
          <label>Country Code</label>
          <input id="planCountry" type="text" />
        </div>
      </div>
      <div class="row">
        <div>
          <label>Max Days Old</label>
          <input id="planDays" type="number" />
        </div>
        <div>
          <label>Target Postings</label>
          <input id="planTarget" type="number" />
        </div>
      </div>
      <button id="resumePlanBtn" onclick="resumePlan()">Approve & Fetch Postings</button>
    </div>

    <div id="resultCard" class="card hidden">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
        <h2 id="briefTitle" style="margin:0;"></h2>
        <span id="outlookBadge" class="badge"></span>
      </div>
      <p id="outlookReason" class="subtitle" style="margin-top:0.35rem;"></p>
      <p id="briefSummary"></p>

      <div id="metricsGrid" class="grid-metrics"></div>

      <h3>Insights</h3>
      <ul id="insightsList"></ul>

      <h3>Recommendations</h3>
      <div id="recsBox"></div>

      <h3>Run Notes & Traceability</h3>
      <div id="runNotesBox"></div>

      <details style="margin-top:1rem;">
        <summary style="cursor:pointer; color:var(--accent);">View Raw JSON & Markdown</summary>
        <h4>Markdown</h4>
        <pre id="rawMd"></pre>
        <h4>JSON</h4>
        <pre id="rawJson"></pre>
      </details>
    </div>
  </div>

<script>
let currentThreadId = null;
let currentQuestions = [];

function setStatus(msg, isError = false) {
  document.getElementById('statusMsg').textContent = isError ? '' : msg;
  document.getElementById('errorMsg').textContent = isError ? msg : '';
}

function hidePauses() {
  document.getElementById('clarifyCard').classList.add('hidden');
  document.getElementById('planCard').classList.add('hidden');
}

async function startRun() {
  const req = document.getElementById('requestInput').value.trim();
  const userId = document.getElementById('userIdInput').value.trim() || 'web_user';
  const requirePlan = document.getElementById('planApprovalChk').checked;
  if (!req) { setStatus('Please enter a hiring request.', true); return; }

  hidePauses();
  document.getElementById('resultCard').classList.add('hidden');
  setStatus('Running LangGraph intake & analysis...');
  document.getElementById('startBtn').disabled = true;

  try {
    const resp = await fetch('/api/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ request: req, user_id: userId, require_plan_approval: requirePlan })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Request failed');
    handleGraphResponse(data);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    document.getElementById('startBtn').disabled = false;
  }
}

function handleGraphResponse(data) {
  currentThreadId = data.thread_id;
  if (data.status === 'interrupted') {
    setStatus('Graph paused on thread ' + currentThreadId + ' awaiting user input.');
    const intr = data.interrupt || {};
    if (intr.type === 'clarification') {
      currentQuestions = intr.questions || [];
      document.getElementById('clarifyReason').textContent = (intr.ambiguity_reasons || []).join(' • ');
      const container = document.getElementById('clarifyFields');
      container.innerHTML = '';
      currentQuestions.forEach((q, idx) => {
        const lbl = document.createElement('label');
        lbl.textContent = `Q${idx + 1}: ${q}`;
        const inp = document.createElement('input');
        inp.type = 'text';
        inp.id = `clarify_ans_${idx}`;
        inp.placeholder = 'Enter answer (or leave blank for safe default)';
        container.appendChild(lbl);
        container.appendChild(inp);
      });
      document.getElementById('clarifyCard').classList.remove('hidden');
    } else if (intr.type === 'plan_review') {
      const p = intr.search_plan || {};
      document.getElementById('planTitles').value = (p.title_variants || []).join(', ');
      document.getElementById('planLocation').value = p.location || '';
      document.getElementById('planCountry').value = p.country_code || 'us';
      document.getElementById('planDays').value = p.max_days_old || 30;
      document.getElementById('planTarget').value = p.target_postings || 50;
      document.getElementById('planCard').classList.remove('hidden');
    }
    return;
  }

  hidePauses();
  setStatus('Completed on thread ' + currentThreadId);
  renderBrief(data);
}

async function resumeClarify() {
  const answers = {};
  currentQuestions.forEach((q, idx) => {
    answers[q] = document.getElementById(`clarify_ans_${idx}`).value.trim();
  });
  await resumeThread(answers);
}

async function resumePlan() {
  const payload = {
    title_variants: document.getElementById('planTitles').value.split(',').map(s => s.trim()).filter(Boolean),
    location: document.getElementById('planLocation').value.trim(),
    country_code: document.getElementById('planCountry').value.trim(),
    max_days_old: Number(document.getElementById('planDays').value || 30),
    target_postings: Number(document.getElementById('planTarget').value || 50),
  };
  await resumeThread(payload);
}

async function resumeThread(payload) {
  hidePauses();
  setStatus('Resuming paused LangGraph thread ' + currentThreadId + '...');
  try {
    const resp = await fetch(`/api/runs/${currentThreadId}/resume`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ payload })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Resume failed');
    handleGraphResponse(data);
  } catch (err) {
    setStatus(err.message, true);
  }
}

function renderBrief(data) {
  const b = data.brief;
  const m = data.metrics || {};
  document.getElementById('resultCard').classList.remove('hidden');
  document.getElementById('briefTitle').textContent = `${b.role} — ${b.location}`;

  const rating = b.hiring_outlook.rating;
  const badge = document.getElementById('outlookBadge');
  badge.textContent = rating;
  badge.className = 'badge ' + (rating.startsWith('Hard') ? 'Hard' : rating);
  document.getElementById('outlookReason').textContent = b.hiring_outlook.reason;
  document.getElementById('briefSummary').textContent = b.summary;

  const grid = document.getElementById('metricsGrid');
  const medianTxt = m.salary_median != null ? `${m.target_currency} ${Number(m.salary_median).toLocaleString()}` : 'N/A';
  const bandTxt = (m.salary_p25 != null && m.salary_p75 != null)
    ? `${m.target_currency} ${Number(m.salary_p25).toLocaleString()}–${Number(m.salary_p75).toLocaleString()}`
    : 'N/A';
  grid.innerHTML = `
    <div class="metric-box"><div class="metric-val">${m.relevant_postings ?? 0}</div><div class="metric-lbl">Relevant Postings</div></div>
    <div class="metric-box"><div class="metric-val">${m.salary_disclosure_pct ?? 0}%</div><div class="metric-lbl">Pay Disclosed (${m.disclosed_salary_count ?? 0})</div></div>
    <div class="metric-box"><div class="metric-val">${medianTxt}</div><div class="metric-lbl">Annual Median</div></div>
    <div class="metric-box"><div class="metric-val">${bandTxt}</div><div class="metric-lbl">Middle 50% (P25-P75)</div></div>
  `;

  const ul = document.getElementById('insightsList');
  ul.innerHTML = '';
  (b.insights || []).forEach(ins => {
    const li = document.createElement('li');
    li.innerHTML = `<span class="badge ${ins.confidence}">${ins.confidence} · ${ins.postings_count} postings</span> <strong>${ins.category}:</strong> ${ins.finding}`;
    li.style.marginBottom = '0.5rem';
    ul.appendChild(li);
  });

  document.getElementById('recsBox').innerHTML = `
    <p><strong>Suggested Title:</strong> ${b.recommendations.suggested_job_title}</p>
    <p><strong>Recommended Salary Band:</strong> ${b.recommendations.salary_band}</p>
    <p><strong>Lead Skills:</strong> ${(b.recommendations.top_skills_to_lead_with || []).join(', ')}</p>
  `;

  const rn = b.run_notes || {};
  const qaHtml = (rn.clarifying_questions_asked || []).map(t => `<li>Q: ${t.question} → A: ${t.answer}</li>`).join('') || '<li>None (request was clear)</li>';
  const assumpHtml = (rn.assumptions || []).map(a => `<li>${a}</li>`).join('');
  document.getElementById('runNotesBox').innerHTML = `
    <p>Raw fetched: ${rn.postings_fetched_raw} | Deduped: ${rn.postings_after_dedupe} | Relevant: ${rn.postings_analysed_relevant} | Search retries: ${rn.search_retries}</p>
    <p><strong>Clarifying Q&A:</strong></p><ul>${qaHtml}</ul>
    <p><strong>Assumptions & Notes:</strong></p><ul>${assumpHtml}</ul>
  `;

  document.getElementById('rawMd').textContent = data.brief_markdown || '';
  document.getElementById('rawJson').textContent = data.brief_json || '';
}
</script>
</body>
</html>
"""


def _format_graph_result(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    interrupts = result.get("__interrupt__")
    if interrupts:
        first = interrupts[0]
        val = getattr(first, "value", first)
        return {
            "thread_id": thread_id,
            "status": "interrupted",
            "interrupt": val,
        }

    brief = result.get("market_brief")
    metrics = result.get("market_metrics")
    return {
        "thread_id": thread_id,
        "status": "completed",
        "brief": brief.model_dump() if brief else None,
        "metrics": metrics.model_dump() if metrics else None,
        "brief_json": result.get("brief_json", ""),
        "brief_markdown": result.get("brief_markdown", ""),
        "user_preferences": result.get("user_preferences", {}),
    }


def create_app(graph_instance: Any = None, store_instance: InMemoryStore | None = None) -> FastAPI:
    """Create FastAPI app with optional injected compiled LangGraph for testing."""
    api = FastAPI(title="Talent Market Scout Agent", version="0.1.0")
    shared_store = store_instance or InMemoryStore()
    scout_graph = graph_instance or build_scout_graph(store=shared_store)

    @api.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        cfg = get_settings()
        provider = cfg.active_jobs_provider
        jobs_ok = bool(cfg.serpapi_api_key) if provider == "serpapi" else bool(cfg.adzuna_app_id and cfg.adzuna_app_key)
        return {
            "status": "ok",
            "llm_provider": cfg.llm_provider,
            "jobs_provider": provider,
            "jobs_api_configured": jobs_ok,
            "mermaid": scout_graph.get_graph().draw_mermaid(),
        }

    @api.get("/api/preferences/{user_id}")
    def get_preferences(user_id: str) -> dict[str, Any]:
        item = shared_store.get(("user_preferences", user_id), "scout_prefs")
        return {"user_id": user_id, "preferences": item.value if item else {}}

    @api.post("/api/runs")
    def start_run(body: StartRunRequest) -> dict[str, Any]:
        thread_id = f"web-{uuid.uuid4().hex[:10]}"
        config = {"configurable": {"thread_id": thread_id, "user_id": body.user_id}}
        result = scout_graph.invoke(
            {
                "user_id": body.user_id,
                "raw_request": body.request.strip(),
                "require_plan_approval": body.require_plan_approval,
            },
            config=config,
        )
        return _format_graph_result(thread_id, result)

    @api.post("/api/runs/{thread_id}/resume")
    def resume_run(thread_id: str, body: ResumeRunRequest) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        try:
            state_snap = scout_graph.get_state(config)
            if not state_snap or not state_snap.values:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found.")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid thread state: {exc}") from exc

        result = scout_graph.invoke(Command(resume=body.payload), config=config)
        return _format_graph_result(thread_id, result)

    return api


app = create_app()
