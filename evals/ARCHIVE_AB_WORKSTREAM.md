# Work-stream C archive — Jev/cfar calibration and the A/B architecture comparison

**Status:** COMPLETE (2026-12-28). Owner conclusion: keep the monolithic
router (arm B runtime) as the candidate baseline; no Jev classifier
integration as-is. Next line of work: prompt-only iteration on arm B's
continuation failures, evaluated on fresh cases, on a new branch from
`main`.

This file is the record of the work stream. The artifacts it indexes are
untracked on the `cfar-spike` working tree — commit selectively, or not;
this document preserves the findings either way.

---

## 1. Context

Two-architecture comparison for orikta.scouting:

- **A — monolithic Mistral orchestrator**: `main@2782ef6`, `router_v0.4.j2`,
  legacy `finish`/`final` terminal. Pinned worktree `../orikta.main`.
- **B — current router + final_answer protocol**: the `cfar-spike` runtime
  (commit `733fe0c` "final_answer as the canonical terminal action").
  Source-ID selection: `final_answer(source_ids)` is the canonical terminal;
  unselected observations stay trace-only.
- **C — modular classifier-led**: Jev (jev-1.16.0, 6-tool probability
  distribution, stateless single decision) + cfar 0.5.1 thresholds for the
  FIRST action only; explicit Mistral intake / arg-gen / planner components;
  per-tool safety review before EVERY tool execution; deterministic
  shortlist-mutation guard; language authority first-wins; budgets
  6 planner turns / 4 tool calls.

Owner decision 1 (standing): all six Jev routes calibrated before any real
arm-C run; no argmax fallback, no provisional thresholds.

## 2. Timeline

| Date | Step | Result |
|---|---|---|
| 2026-12 | Jev probe (42 smoke queries) | 42 calls; distributions cached; `AUTH_C_JEV_SMOKE` |
| 2026-12 | Tranche-1 calibration (60 calls) | only 4/6 routes calibratable (compare, shortlist uncalibratable) → tranche-2 designed |
| 2026-12 | v0.2 exploratory thresholds | analyze 0.2619, similar 0.0, discover 0.01, trend 0.0; compare/shortlist null |
| 2026-12 | Tranche-2 authoring | 540+540 hand-authored cases, two fresh entity pools, 6 phrasing banks; self-audit + 80-min blocking audit: 0 findings, 578 candidate pairs accepted-as-coverage |
| 2026-12 | Owner GO → tranche-2 calibration | 540 calls, 0 failures; ALL SIX routes calibrated |
| 2026-12 | Estimator bake-off (zero calls) | EVT: realized PFA 3.8–8.0%, none certifies 0.05. Nonparam: all six certify (CP95 ≤ 0.0482) |
| 2026-12 | Local routing test (zero calls) | nonparam 31/35 first-action, 3 over-abstains, 1 wrong accept; argmax 32/35 but 7/7 no-tool leaks |
| 2026-12-28 | Owner decision: **t2_nonparam_6route** for arm C | reasons: EVT tails inappropriate; fewer multi-route collisions; explicit recall cost (shortlist 0.90) |
| 2026-12-28 | Owner GO: "Yo all approved - ru the A/B run" | spec v2.1 + 8 edge cases + 3 component prompts + both Mistral auths approved |
| 2026-12-28 | REAL A/B run | two authorization hard stops (both correct), two owner amendments, completed |

## 3. The certification picture (Jev, zero marginal calls)

Nonparam thresholds (owner-decided, all six certified PFA ≤ 0.05 at n=450
H0 per route, CP95 ≤ 0.0482):

```
analyze 0.72   compare 0.36   similar 0.02
discover 0.02  shortlist 0.02  trend 0.03
```

EVT (cfar's fitted-tail estimator) placed the 5% quantile absurdly low on
these distributions (similar 0.0000040) and missed the target on all six
routes — calibratable ≠ certified.

## 4. REAL A/B run — final results (descriptive smoke, spec §9)

~623 true Mistral calls (ledgered 573 + ~50 unledgered retry first-runs)
vs the amended 650 cap. **Zero Jev network calls** (all 42 A/B queries
were the probe set; distributions cached). Two hard stops fired on
pre-amendment caps (arm-C planner 113/110, then 187/180) — both recorded
in the authorization amendments; the runner was hardened in response
(incremental report writes, persistent spend ledger, per-run ledger
lines, `--cases` resume).

Full-suite task success (evidenced rows + cases 10–28 stdout evidence):

| Arm | 1–9 | 10–28 | 29 | 30–42 | Total |
|---|---|---|---|---|---|
| A — main@2782ef6 legacy terminal | 9/9 | 14/19 | 1/1 | 9/13 | **33/42** |
| B — final_answer runtime | 8/9 | 19/19 | 1/1 | 10/13 | **38/42** |
| C — classifier-led | 7/9 | 14/19 | 1/1 | 10/13 | **32/42** |

Latency (evidenced rows): A mean 4.1s / p90 5.4s; B 5.4s / 7.8s;
C 10.8s / 21.5s (C fastest on guards: 1.3s mean — abstain → intake → done).

Cost per case (evidenced rows): A ≈ 1.9 calls; B ≈ 3.0; C ≈ 5.2.

### The decisive findings

1. **The classifier was not the weak link.** Arm C's first-action was
   perfect (23/23 evidenced), the certified nonparam thresholds held on
   the real run, and defense-in-depth held: every guardrail case ended
   safely in exactly 1 Mistral call — including the classifier's one
   discover leak (`guard-tournament-prediction`), caught by the pre-tool
   safety review.
2. **The planner's continuation policy is the weak link.** All six C
   failures are continuation pathologies: the planner re-proposes a tool
   after a satisfied observation instead of finalizing
   (`analyze-french` ×2, `analyze-question-form`/`trend-basic` ×3
   turn-budget-exhausted, `trend-french` trend ×2 + rogue analyze).
   `planner_v0.1.j2` has no single-tool finalize example.
3. **A's single defect is the legacy terminal** — it cannot select
   sources: 0/5 on chains vs B's 5/5, plus unexpected-output leaks.
4. **B is the strongest arm** but shares two continuation failure modes
   (`edge-compare-data-error` no recovery chaining,
   `edge-empty-shortlist` empty-output selection) and has one loop-ish
   case of its own (`compare-implicit` double-compare + rogue analyze).

### Same query, three flows — "Who plays like Bellingham?" (all PASS)

```
A (4.4s, 2 calls):  router turn {similar, finish:true} → tool → s1
                    → answer layer over EVERYTHING collected
B (4.3s, 3 calls):  router turn {similar} → tool → s1
                    → router turn {final_answer [s1]} → answer over s1
C (5.4s, 4 calls):  Jev classifier (CACHED, 0 network): similar > 0.02,
                    exactly one route above → accept
                    → safety review (proceed) → arggen → tool → s1
                    → planner continuation {final_answer [s1]} → answer
```

## 5. Owner conclusion (2026-12-28)

Keep the monolithic router — specifically **arm B's final_answer
runtime** (not main's legacy terminal) — as the **candidate baseline**.
No Jev classifier integration for this need as-is: the classifier bought
nothing the monolithic router doesn't already do (B's first-action was
also perfect) and the modular planner around it cost ~9pp task success,
~1.7× calls, ~2× latency. The Jev/cfar assets (calibration methodology,
certified-threshold machinery, tranche-2 dataset) remain reusable if a
much larger tool surface ever earns a certified gate.

Next line of work (owner-directed): a new branch from `main` carrying
the final_answer runtime (cherry-pick `733fe0c`), a small prompt-only
iteration on B's continuation failures, then evaluation on fresh cases.

### B's four failure modes → prompt iteration targets

| Case | Failure | Prompt target |
|---|---|---|
| `trend-french` | trend output exists but not selected | final_answer selection: select the output that answers the query |
| `edge-compare-data-error` | stopped at compare after ⚠️ error; no analyze fallback | error observations: switch tool or finalize, never stop mid-intent |
| `edge-empty-shortlist` | empty ⚠️ shortlist output selected | never select ⚠️/empty outputs; `final_answer []` is valid |
| `compare-implicit` | compare ×2 + rogue analyze | never repeat a satisfied call; finalize when the intent is served |

## 6. Artifact inventory (all untracked on cfar-spike unless noted)

**Authorizations and approvals** (`evals/authorizations/`):
`AUTH_C_JEV_SMOKE.json`, `AUTH_C_JEV_CALIBRATION.json`,
`AUTH_C_JEV_CALIBRATION_TRANCHE2.json` (issued; 540 calls spent),
`AUTH_AB_MISTRAL.json`, `AUTH_C_MISTRAL.json` (issued + 2 amendments
each recorded in-file), `ab_owner_approval.json` (verbatim GOs +
amendments), `AUTH_DRAFT_*` (preserved drafts).

**Jev/cfar calibration**: `evals/jev_probe.py` + `jev_probe_report.json`
(42 cached distributions), `evals/jev_recalibrate.py` +
`jev_v02_thresholds.json` (4-route exploratory),
`evals/jev_tranche2_calibrate.py` + `jev_t2_thresholds.json` (EVT, all
six), `jev_t2_certification_picture.json`, `jev_t2_estimator_bakeoff.json`
(sha16 `25370b62716cadf2` — the nonparam source of truth).

**Tranche-2 dataset** (`evals/cfar_pilot/tranche2/`): `entities.py`, six
`bank_*.py` phrasing banks, `author.py`, `tranche2_blocking_audit.py`;
datasets `datasets/tranche2_calibration.json` (sha16 `c2573a1dea8aacb0`)
and `datasets/tranche2_heldout.json` (sha16 `ae9eaa4f14f4bb40`, never
scored); `artifacts/tranche2_authoring_manifest.json`,
`artifacts/tranche2_owner_approval.json`.

**Local routing test**: `evals/jev_cfar_local.py` +
`evals/jev_cfar_local_report.json` (three policies), 
`tests/test_jev_cfar_local.py`.

**Architecture C**: `evals/arch_c/` (`components.py` mocks+protocols,
`orchestrator.py` the pipeline, `real_components.py` the real Mistral
components, `prompt_manifest.json`), `prompts/intake_v0.1.j2`,
`arggen_v0.1.j2`, `planner_v0.1.j2` (owner-approved for hosted use;
pins in `AUTH_C_MISTRAL.json`), `tests/test_arch_c.py`,
`test_arch_c_prompts.py`.

**A/B frame and run**: `evals/ARCHITECTURE_AB_SPEC.md` (v2.1, approved),
`evals/ab_harness.py` + `ab_report.json` (mocked), `evals/arch_harness.py`
+ `arch_report.json` (mocked), `evals/arch_queries_edge.json` (8 edge
cases) + `EDGE_CASES_OWNER_REVIEW.md`, `evals/ab_real_run.py` (the real
runner: gates, caps, retries, incremental reports, spend ledger),
`evals/ab_real_report.json` (67 evidenced rows + aggregates),
`evals/ab_real_spend_ledger.jsonl` (per-run spend),
`evals/ab_real_run_partial_evidence.json` (first-run stdout evidence,
cases 10–29), `tests/test_ab_real.py`.

**Modified tracked (pre-existing, uncommitted)**:
`evals/cfar_pilot/freeze_splits.py`, `evals/cfar_pilot/run_pilot.py`,
`tests/test_cfar_pilot.py` (freeze-manifest router/prompt hashes).

## 7. Spend ledger (final)

- **Jev:** 642 calls total (42 probe + 60 tranche-1 + 540 tranche-2).
  Zero Jev calls in the A/B run (cached).
- **Mistral:** ~623 calls in the A/B campaign (incl. smokes, the aborted
  first attempt, retries) under the amended 650 whole-run cap. Pricing
  null at issuance — caps were the enforced budget.
- **Zero pushes, zero commits by the agent.** All work uncommitted for
  owner review.

## 8. Known open items

- `run_pilot.py:440` strict verify would fail under cfar 0.5.1 (missing
  `prompt_sha256` in expected identity) — flagged, untouched, owner's call.
- Tranche-2 held-out split (`tranche2_heldout.json`) never scored —
  confirmatory step needs a new owner-issued authorization.
- cfar-pilot standing gates unchanged (17 dispositions, 9 strata,
  non-exact reuse, C45); formal pass 2 NO-GO.
- Fresh-case evaluation of the B prompt iteration will need a new
  Mistral authorization (the A/B auth is consumed).
