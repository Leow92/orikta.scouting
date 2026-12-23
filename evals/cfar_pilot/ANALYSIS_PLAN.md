# ANALYSIS PLAN — cfar/Jev tool-routing pilot (pre-registered)

Pre-registered BEFORE any freeze, calibration, or scoring. Implements
the pilot spec (`orikta-cfar-jev-tool-routing-pilot`) with the five
amendments from the conditional approval, plus the tranche-1 REJECT
adjudications (commits `3c01ea5` and `fc39a3c4`). Any deviation
discovered after scoring must be reported, not silently applied.

## 1. Objective and claim scope (frozen)

- Measure **tool selection** on the Orikta router's six tools
  (analyze, compare, similar, discover, shortlist, trend).
- **Classification-only.** No argument-generation claim is made or
  implied; `expected_args` are recorded for a later, separately-gated
  pilot.
- Claim scope: **conditional single-tool routing** — nothing about
  multi-tool chains, nothing system-wide.
- Budget: **0.05 per tool — a PROPOSED exploratory budget, pending
  owner approval.** NOT an approved budget; never called a standard
  budget. No guardrail claim is made from one normalized Choice
  distribution. `over_budget` flags are adjudication input, not a
  self-applied pass/fail.
- Offline pilot: NOTHING touches production routing. No routing change
  ships from these results without a separate decision.

## 2. Arms (3)

| Arm | Policy |
|-----|--------|
| `existing-router` | The production router's FIRST routing decision per query (live Mistral call). Full coverage by construction. |
| `jev-argmax` | Hosted Jev Choice (`jev-1.16.0`, pinned — mismatch is a hard error); select argmax tool. Full coverage. |
| `jev+cfar` | Jev probabilities + cfar 0.5.1 per-tool thresholds. **Exactly one tool above threshold → select; zero or multiple → ABSTAIN. Never fall back to argmax or the router inside the arm.** |

Arm evaluation order is randomized with a recorded seed (20241222) —
no fixed ordering bias; the order is reported in
`randomization.arm_evaluation_order`.

## 3. Data and set roles

| Set | n | Role |
|-----|---|------|
| `dev.json` | 60 | Engineering gate (passed 60/60). Excluded from calibration and held-out; reference set for the audit. Never re-scored as evidence. |
| `dev_hard.json` | 78 + 12 | Hard-case gate (passed 96.2%, errors abstainable). Same exclusions as dev. |
| `calibration.json` | 60 | cfar calibration only (10/tool, 30 EN / 30 FR, split-level strata 24/18/12/6, 32 clusters — see DATASET_PROTOCOL.md). |
| `heldout.json` | 60 | Held-out validation + arm scoring. Disjoint from calibration and all reference sets: disjoint cluster IDs, disjoint player pools, no row alignment (audit-enforced). |
| `review_missing_context.json` | 12 | **Persistent diagnostic set** evaluated by all three arms. Intentionally reuses dev_hard ambiguous cases (documented exemption in the audit) — NOT independent held-out evidence. Independent flags: 8 missing_context / 1 chained / 4 two_way. |
| `evals/golden_queries.json` | — | Regression-only for the production app; not part of this pilot's scoring. |

## 4. Protocol (freeze-before-score)

1. **Audit.** `python -m audit_datasets` must return 0 findings
   (word-boundary slot normalization, exact templates, same-player
   overlaps incl. partial, near-dups cross-split / vs references /
   within-split, query-examples-only prompt variants, mirrored-design
   permutation null, cluster checks). Blocking.
2. **Freeze — owner-gated.** The owner adjudicates, flips the
   ADJUDICATION.md status away from `resubmission`, and creates
   `artifacts/owner_approval.json` referencing the final
   ADJUDICATION.md hash. `python -m freeze_splits` refuses on
   resubmission status, refuses without a matching owner approval,
   then writes `artifacts/freeze_manifest.json`: model pin, scorer
   prompt hash, calibration/heldout/labeling-guide/protocol/
   **analysis-plan**/**adjudication**/**owner-approval** hashes,
   budgets, per-case assignments.
3. **Calibrate.** `cfar.calibrate_from_texts` on the 60-case
   calibration set with the full canonical prompt CONTENT (sorted
   JSON, not a hash marker) and `scorer_identity=` recorded;
   `manifest.verify_identity(strict=True)` must return empty.
4. **Validate — postconditions are hard requirements.**
   `cfar.validate_from_texts` on the 60-case held-out set;
   `report.contaminated is False`, `report.identity_checked`, and
   `report.unverified_routes == []` — anything else stops the pilot.
5. **Score — cache-accounted.** Live calls are PREDICTED from a
   start-of-run cache snapshot (unique uncached queries across
   calibration + held-out + review); after scoring, the observed call
   count must equal predicted-new + cold-sample size exactly, or the
   pilot hard-stops. Cold latency on a seeded 5-query sample
   (`randomization.cold_sample`) with cache disabled; per-query warm
   latencies recorded for Jev p50/p95/p99.
6. `run_pilot.py` refuses to score without a verified freeze
   (`_verify_freeze` re-checks every hash, including the
   owner-approval artifact).

**Change rule:** if the scorer prompt changes at any point, the dev
gate is re-run and a fresh held-out split is authored — no exceptions.
Dataset edits after freeze invalidate the freeze (hash mismatch →
hard stop).

## 5. Metrics (pre-registered)

Primary endpoint (held-out, per arm):

- **Joint correctness** — fraction of held-out cases where the arm's
  prediction equals `expected_tool` (abstain counts as incorrect for
  this endpoint), with exact Clopper-Pearson 95% CI **and a cluster
  bootstrap 95% CI** (cases cluster by design; clusters are resampled
  with replacement, 2000 replicates, seed 20241222). The effective
  sample size for clustered data is the cluster count (31 for
  tranche-1 held-out), reported alongside.

Secondary endpoints:

- **Accepted precision** — correctness among non-abstained (cfar
  arm), with exact CI.
- **Coverage** — fraction non-abstained, with exact CI; zero-trigger
  and multi-trigger rates reported separately.
- **Per-tool coverage, correctness, AND joint correctness** (joint =
  correct-and-accepted k/n_own) with exact CIs — reported separately,
  never aggregated to hide a per-tool failure.
- **Confusion matrix** including an `other` column (predictions
  outside the six tools, e.g. router actions).
- **Per-tool false activation** (cfar arm, held-out H0 per tool,
  one-vs-rest): k/n, exact CI, the 0.05 PROPOSED budget, and an
  `over_budget` flag. Exploratory — reported for adjudication, no
  pass/fail claim.
- **Boundary report** — per boundary pair (analyze-trend,
  analyze-compare, analyze-similar, similar-discover,
  discover-shortlist), denominators from case `boundary` METADATA;
  pair confusions (expected a → predicted b or b→a) reported
  separately from other wrong predictions.
- **Pairwise arm comparisons** — exact McNemar (two-sided binomial on
  discordant pairs) for all 3 arm pairs, with Holm-Bonferroni
  correction across the family of 3. Reported as p_exact and p_holm;
  no significance claim is self-applied at tranche-1 size.
- **Latency** — cold / warm / router separated; Jev warm per-query
  p50/p95/p99; router p50/p95/p99.
- **Review-set diagnostics** (all three arms, per case): router
  action, argmax choice + winner, cfar choice + abstention, with the
  case's independent flags. **Confident context failures** —
  missing_context (argmax arm) and missing_context OR chained (cfar
  arm) cases with winner ≥ 0.90.

## 6. Decision rules and gates

- **Tranche-1 (this run): 60 + 60.** Purpose: calibration viability +
  CI-width estimation + review-set behavior. All results reported
  with exact CIs and cluster bootstrap; no pass/fail gate is
  self-applied.
- **STOP conditions** (halt and return to the adjudicator before any
  further tranche): freeze violation; scorer identity mismatch;
  contamination refusal or any unmet validation postcondition;
  cache-accounting mismatch; any confident context failure
  (winner ≥ 0.90) by the cfar arm on a missing_context or chained
  review case.
- **Tranche-2 (540 + 540) — pre-registered sizing rule (round 3.1):**
  only on the adjudicator's explicit approval of the tranche-1
  report. If tranche 2 remains balanced, 540 cases per split
  provides 90 H1 and 450 H0 cases per route. The H0 count is the
  binding constraint: with n=50 H0, even zero observed false
  activations gives a Clopper-Pearson 95% upper bound of 5.82% —
  a 0.05 target is NOT certifiable on tranche-1 calibration
  regardless of estimator (minimum certifying n at zero exceedances:
  59); at n=450 the zero-exceedance bound is 0.67% and up to 14
  exceedances still certify 0.05. Sizing therefore uses the
  CLUSTER-AWARE conservative interval width (the widest observed
  across passes, with effective n = cluster count), never the
  best-looking pass. Tranche-2 datasets must pass the same audit +
  freeze protocol; calibration may be refreshed on the larger
  calibration set, but the held-out tranche-2 set is authored
  fresh and frozen before any scoring.
- **Interpretation guardrails:** coverage/precision trade-offs are
  reported jointly — an arm is never summarized by one number;
  over-budget false activations are listed per tool even when the
  aggregate looks acceptable; the review set is never counted as
  held-out evidence; multiplicity is handled by Holm correction
  within the pairwise family, and all CIs are reported as-is — wide
  intervals are a finding, not a failure.

## 7. Operational constraints

- `TYPESAFE_API_KEY` is loaded from the environment, never printed,
  logged, or written into artifacts; the Jev adapter redacts nothing
  else because nothing else secret exists.
- Model pin `jev-1.16.0` enforced on every response; mismatch is a
  hard error. Adapter version and prompt hash are part of the cache
  key, so a prompt change can never serve stale scores.
- Disk cache: one hosted request per unique query; usage
  (input/output tokens) counted and reported; every live call
  accounted against the start-of-run snapshot.
- All pilot code runs offline from the production app's import path;
  the only production touchpoint is the read-only
  `existing-router` arm.
