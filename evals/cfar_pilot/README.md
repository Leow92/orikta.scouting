# cfar tool-routing pilot (offline)

Measures whether Orikta calls the right tool, and whether cfar improves
reliability through calibrated acceptance or abstention. **Offline only —
no production routing changes, no guardrail claims.**

## Frozen decisions

| Decision | Value |
|---|---|
| Jev model | `jev-1.16.0` (pinned; response model mismatch = hard error) |
| FA budget | 0.05 per tool — **exploratory pilot only**, not a standard budget, no system-wide guarantee |
| cfar arm policy | zero/multiple triggers → abstain; never fall back to argmax or the router |
| Scoring | one Choice question `tool`, 6 options; full distribution preserved |
| Calibration API | `cfar.calibrate_from_texts` / `validate_from_texts` (case-hash contamination checks) |
| Cache | shared disk cache across all six route scorers, keyed by (model, adapter version, query) |

## Workflow

```
phase A (now)     run_dev.py        → dev-set confusion matrix + score
                                    distributions → USER GATE
phase B (after)   author + adjudicate calibration.json / heldout.json
                  (600+600 preferred; 300+300 = explicitly exploratory)
phase C           run_pilot.py      → thresholds, 3 arms, FA rates,
                                    exact CIs, sanitized report, GO/NO-GO
```

Dev queries (60, 10/tool, EN+FR, boundary pairs) are **excluded** from
calibration and held-out. `evals/golden_queries.json` stays
regression-only — never used for calibration or validation.

## Commands

```bash
cd evals/cfar_pilot
TYPESAFE_API_KEY=… python -m run_dev   # phase A — the gate
TYPESAFE_API_KEY=… python -m run_pilot # phase C — after datasets exist
```

## Secrets & artifacts

`TYPESAFE_API_KEY` is read from the environment only — never in source,
logs, caches, or errors. `cache/`, `artifacts/`, `logs/`, and manifests
are gitignored.

## Honest-reporting rules

- `over_budget` fails the pilot; `inconclusive` is not a pass.
- Recall intervals at 100 H1 per tool are wide — report them as they are.
- Do not claim improved routing from threshold calibration alone; the
  held-out tool labels are the source of truth.
- Any tuning after seeing held-out results requires a fresh held-out split.
