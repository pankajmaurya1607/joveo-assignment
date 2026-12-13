# Sample Runs

This folder holds two complete end-to-end runs generated with live LLM + Adzuna API calls:

1. `clear_run/` — Clear request (`"Data Analyst, Bangalore"`), skipping Step 2 clarification pause (`brief.json`, `brief.md`, `run_trace.json`).
2. `ambiguous_run/` — Ambiguous request (`"Engineer, Texas"`), triggering Step 2 HITL pause with 1–3 clarifying questions and `Command(resume=...)` (`brief.json`, `brief.md`, `clarification.md`, `run_trace.json`).
