# ANALYSIS PLAN — cfar/Jev tool-routing pilot (pre-registered)

Pre-registered BEFORE any freeze, calibration, or scoring. Implements
the pilot spec (`orikta-cfar-jev-tool-routing-pilot`) with the five
amendments from the conditional approval, plus the tranche-1 REJECT
adjudication (commit `3c01ea5`). Any deviation discovered after scoring
must be reported, not silently applied.

## 1. Objective and claim scope (frozen)

- Measure **tool selection** on the Orikta router's six tools
  (analyze, compare, similar, discover, shortlist, trend).
- **Classification-only.** No argument-generation claim is made or
  implied; `expected_args` are recorded for a later, separately-gated
  pilot.
- Claim scope: **conditional single-tool routing** — nothing about
  multi-tool chains, nothing system-wide.
- Budget: **0.05 per tool — an exploratory budget, approved for
  exploratory use only.** Never called a standard budget. No guardrail
  claim is made from one normalized Choice distribution.
- Offline pilot: NOTHING touches production routing. No routing change
  ships from these results without a separate decision.

## 2. Arms (3)

| Arm | Policy |
|-----|--------|
| `existing-router` | The production router's FIRST routing decision per query (live Mistral call). Full coverage by construction. |
| `jev-argmax` | Hosted Jev Choice (`jev-1.16.0`, pinned — mismatch is a hard error); select argmax tool. Full coverage. |
| `jev+cfar` | Jev probabilities + cfar 0.5.1 per-tool thresholds. **Exactly one tool above threshold → select; zero or multiple → ABSTAIN. Never fall back to argmax or the router inside the arm.** |

## 3. Data and set roles

| Set | n | Role |
|-----|---|------|
| `dev.json` | 60 | Engineering gate (passed 60/60). Excluded from calibration and held-out; reference set for the audit. Never re-scored as evidence. |
| `dev_hard.json` | 78 + 12 | Hard-case gate (passed 96.2%, errors abstainable). Same exclusions as dev. |
| `calibration.json` | 60 | cfar calibration only (10/tool, 30 EN / 30 FR, strata 24/18/12/6). |
| `heldout.json` | 60 | Held-out validation + arm scoring. Disjoint from calibration and all reference sets (audit-enforced). |
| `review_missing_context.json` | 12 | **Persistent diagnostic set** evaluated by all three arms. Intentionally reuses dev_hard ambiguous cases (documented exemption in the audit) — NOT independent held-out evidence. 8 missing_context / 3 two_way / 1 chained. |
| `evals/golden_queries.json` | — | Regression-only for the production app; not part of this pilot's scoring. |

## 4. Protocol (freeze-before-score)

1. **Audit.** `python -m audit_datasets` must return 0 findings
   (slot-normalized templates, same-player overlaps, near-dups
   cross-split and vs references, prompt-template variants). Blocking.
2. **Freeze.** `python -m freeze_splits` writes
   `artifacts/freeze_manifest.json`: model pin, scorer prompt hash,
   calibration/heldout/labeling-guide/protocol/**adjudication** hashes,
   budgets, per-case assignments.
3. **Calibrate.** `cfar.calibrate_from_texts` on the 60-case
   calibration set with `prompts=` and `scorer_identity=` recorded;
   `manifest.verify_identity(strict=True)` must return empty.
4. **Validate.** `cfar.validate_from_texts` on the 60-case held-out
   set — contamination-refusing by default (manifest-wide case-hash
   intersection).
5. **Score.** Held-out scoring via the shared Jev cache; call-count
   check (live calls ≤ unique queries); cold latency on a 5-query
   sample with cache disabled.
6. `run_pilot.py` refuses to score without a verified freeze
   (`_verify_freeze` re-checks every hash).

**Change rule:** if the scorer prompt changes at any point, the dev
gate is re-run and a fresh held-out split is authored — no exceptions.
Dataset edits after freeze invalidate the freeze (hash mismatch →
hard stop).

## 5. Metrics (pre-registered)

Primary endpoint (held-out, per arm):

- **Joint correctness** — fraction of held-out cases where the arm's
  prediction equals `expected_tool` (abstain counts as incorrect for
  this endpoint), with exact Clopper-Pearson 95% CI.

Secondary endpoints:

- **Accepted precision** — correctness among non-abstained (cfar arm).
- **Coverage** — fraction non-abstained; zero-trigger and
  multi-trigger rates reported separately.
- **Per-tool coverage and correctness** with exact CIs — reported
  separately, never aggregated to hide a per-tool failure.
- **Confusion matrix** including an `other` column (predictions
  outside the six tools, e.g. router actions).
- **Per-tool false activation** (cfar arm, held-out H0 per tool,
  one-vs-rest): k/n, exact CI, the 0.05 exploratory budget, and an
  `over_budget` flag. Exploratory — reported, no pass/fail claim.
- **Boundary report** — per boundary pair (analyze-trend,
  analyze-compare, analyze-similar, similar-discover,
  discover-shortlist) with per-pair denominators.
- **Latency** — cold / warm / router separated, p50/p95/p99.
- **Review-set diagnostics** (all three arms, per case): router
  action, argmax choice + winner, cfar choice + abstention.
  **Confident context failures** — missing_context (argmax arm) and
  missing_context + chained (cfar arm) cases with winner ≥ 0.90.

## 6. Decision rules and gates

- **Tranche-1 (this run): 60 + 60.** Purpose: calibration viability +
  CI-width estimation + review-set behavior. All results reported
  with exact CIs; no pass/fail gate is self-applied.
- **STOP conditions** (halt and return to the adjudicator before any
  further tranche): freeze violation; scorer identity mismatch;
  contamination refusal from cfar; any confident context failure
  (winner ≥ 0.90) by the cfar arm on a missing_context or chained
  review case.
- **Tranche-2 (540 + 600):** only on the adjudicator's explicit
  approval of the tranche-1 report. Tranche-2 datasets must pass the
  same audit + freeze protocol; calibration may be refreshed on the
  larger calibration set, but the held-out tranche-2 set is authored
  fresh and frozen before any scoring.
- **Interpretation guardrails:** coverage/precision trade-offs are
  reported jointly — an arm is never summarized by one number;
  over-budget false activations are listed per tool even when the
  aggregate looks acceptable; the review set is never counted as
  held-out evidence.

## 7. Operational constraints

- `TYPESAFE_API_KEY` is loaded from the environment, never printed,
  logged, or written into artifacts; the Jev adapter redacts nothing
  else because nothing else secret exists.
- Model pin `jev-1.16.0` enforced on every response; mismatch is a
  hard error. Adapter version and prompt hash are part of the cache
  key, so a prompt change can never serve stale scores.
- Disk cache: one hosted request per unique query; usage
  (input/output tokens) counted and reported.
- All pilot code runs offline from the production app's import path;
  the only production touchpoint is the read-only
  `existing-router` arm.
