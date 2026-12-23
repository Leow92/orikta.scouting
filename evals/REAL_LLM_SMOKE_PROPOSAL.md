# Real-LLM smoke test — PROPOSAL (not run)

**Status: NO-GO until owner approval.** No hosted calls, no spending.
This document states the query count and cost cap FIRST, per the
standing rule. Everything below executes only after an explicit GO.

## What would run

`evals/run_evals.py` — the golden suite against the REAL orchestrator
LLM with stubbed tools and a stubbed answer layer (exactly the
isolation the suite already implements). The production router
(`agents/router.py` + `prompts/router_v0.4.j2`, final_answer protocol)
is the system under test. No cfar-pilot assets, no held-out data, no
pass-2 tracks are touched.

## Budget — stated before any spending

| Item | Value |
|---|---|
| Queries | 34 golden cases (`evals/golden_queries.json`), dev queries only |
| Runs | 1 pass + at most 1 retry per failed case (the suite's flake policy) |
| Orchestrator turn cap | **110 turns hard stop** (expected ~72: the new protocol costs n tool turns + 1 explicit final_answer per tool case vs legacy n; guardrail cases cost 1) |
| USD ceiling | **$1.00** — pre-attempt stop; at any published nano-tier price this is far above expected spend, but the ceiling is the owner-facing guarantee |
| Model pin | `MISTRAL_ROUTER_MODEL` (default `mistral-5-nano`), `LLM_PROVIDER=mistral` |
| Tools | stubbed (no API-football quota) |
| Answer layer | stubbed (no narrative cost) |

The turn cap is enforced by counting `_llm_turn` calls in the runner and
aborting the suite at the cap. Actual spend is reported per case
(turns × token counts from the API response) in the output.

## What it measures that the mocked A/B could not

The mocked harness (`evals/ab_harness.py`, `evals/ab_report.json`)
isolates protocol structure with scripted turns. Under scripting these
are structural zeros; only a real model makes them informative:

- **Premature / missed finalization** — does the model finalize before
  the work is done, or exhaust budgets without a final_answer?
- **Source-ID validity** — unknown/duplicate `source_ids` rejections
  (`source_id_error` trace events) and recovery behavior.
- **First-action / sequence / argument accuracy** — real routing
  quality under the new no-finish contract.
- **Unexpected outputs** — does final_answer select exactly the
  deliverable set (the upgraded `_check_case` now rejects missing AND
  unexpected outputs, order-sensitively)?

## Acceptance criteria (proposed)

- ≥ 30/34 cases pass the full `_check_case` (actions, args, language,
  visible selection, order).
- Zero `turn_budget_exhausted` / `tool_budget_exhausted` exits.
- Zero unresolved `source_id_error` events (rejections that recover
  within the retry allowance are recorded, not failed).
- Turn count within the 110-turn cap.

Failure of any criterion ⇒ report-only, no production changes without a
further owner decision.

## Explicitly out of scope

- The cfar pilot (its prompt, model, thresholds, datasets) — work
  stream B, closed at iteration 1, gated items unchanged.
- Pass 2 / exploration track — NO-GO per its own authorization gate.
- Any UI or production deployment change.
