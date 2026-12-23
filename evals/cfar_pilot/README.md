# cfar tool-routing pilot (offline)

Measures whether Orikta calls the right tool, and whether cfar improves
reliability through calibrated acceptance or abstention. **Offline only —
no production routing changes, no guardrail claims.**

**Status: tranche-1 resubmission (round 3).** Two tranche-1 attempts
were REJECTED in adjudication (commits `3c01ea5`, then `fc39a3c4`).
Round 3: both splits fully reauthored cluster-first, the audit
rewritten with a negative control on the rejected datasets, the
runner rewritten (all 8 code blockers), freeze governance made
owner-gated. Nothing is frozen, calibrated, or scored until the
resubmission is approved.

## Frozen decisions

| Decision | Value |
|---|---|
| Jev model | `jev-1.16.0` (pinned; response model mismatch = hard error) |
| FA budget | 0.05 per tool — **PROPOSED exploratory budget, pending owner approval** — not an approved budget, not a standard budget, no system-wide guarantee |
| cfar arm policy | zero/multiple triggers → abstain; never fall back to argmax or the router |
| Claim scope | conditional single-tool routing; classification-only (no argument-generation claims) |
| Scoring | one Choice question `tool`, 6 options; full distribution preserved |
| Calibration API | `cfar.calibrate_from_texts` / `validate_from_texts` with `prompts=` + `scorer_identity=`; `verify_identity(strict=True)`; contamination-refusing validation |
| Cache | shared disk cache across all six route scorers, keyed by (model, adapter version, prompt hash, query) |

## Adjudicated workflow

```
gates (passed)   run_dev.py        → 60/60 engineering gate
                run_hard_gate.py  → 96.2% hard-case gate (errors abstainable)
tranche-1        audit_datasets.py → BLOCKING dataset audit (0 findings)
(resubmitted)    ADJUDICATION.md   → round-3 resubmission log
                ANALYSIS_PLAN.md  → pre-registered plan
                ── owner re-adjudication of the resubmission ──
owner            1. flip ADJUDICATION.md status away from "resubmission"
approval         2. create artifacts/owner_approval.json referencing
                   the final ADJUDICATION.md hash
only after       freeze_splits.py  → refuses on resubmission status or
approval           missing/stale owner approval; manifest (incl.
                   analysis-plan, adjudication, owner-approval hashes)
                run_pilot.py      → thresholds, 3 arms, FA rates,
                                   exact CIs + cluster bootstrap,
                                   McNemar+Holm, review diagnostics
tranche-2        author 540+540 fresh → same audit + freeze protocol
                 → only on explicit approval of the tranche-1 report
```

Dev (60) and dev_hard (78 + 12) are **excluded** from calibration and
held-out; they are audit reference sets and already-spent gates.
`evals/golden_queries.json` stays regression-only — never used for
calibration or validation. The review/missing-context set is a
persistent diagnostic set (it reuses the dev_hard ambiguous cases by
design) — never independent held-out evidence.

## Commands

```bash
cd evals/cfar_pilot
../../.venv/bin/python -m audit_datasets   # blocking audit — must be clean
TYPESAFE_API_KEY=… ../../.venv/bin/python -m freeze_splits  # after approval
TYPESAFE_API_KEY=… ../../.venv/bin/python -m run_pilot      # after freeze
```

## Documents

| File | Role |
|---|---|
| `ADJUDICATION.md` | Round-3 resubmission log (freeze-hashed; owner approval references its hash) |
| `ANALYSIS_PLAN.md` | Pre-registered arms, metrics, STOP conditions, tranche gates |
| `DATASET_PROTOCOL.md` | Authoring rules: strata, balance, boundary taxonomy |
| `LABELING_GUIDE.md` | Labeling rules per tool and boundary pair |
| `audit_datasets.py` | The blocking audit (templates, overlaps, near-dups, prompt variants) |

## Secrets & artifacts

`TYPESAFE_API_KEY` is read from the environment only — never in source,
logs, caches, or errors. `cache/`, `artifacts/`, `logs/`, and manifests
are gitignored.

## Honest-reporting rules

- The 0.05 budget is a PROPOSAL pending owner approval: `over_budget`
  is reported per tool with exact CIs — it is a flag for the
  adjudicator, not a self-applied pass/fail.
- An arm is never summarized by one number: coverage, accepted
  precision, and per-tool results are reported jointly.
- `inconclusive` is not a pass. Wide intervals are reported as they are.
- Do not claim improved routing from threshold calibration alone; the
  held-out tool labels are the source of truth.
- Any tuning after seeing held-out results requires a fresh held-out
  split. Any scorer-prompt change re-runs the dev gate and re-authors
  the held-out split.
