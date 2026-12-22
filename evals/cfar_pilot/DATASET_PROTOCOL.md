# Dataset protocol (frozen before tranche-1 authoring)

Governs the construction of the 600+600 calibration/held-out datasets.
Nothing in here may change after adjudication without invalidating the
freeze.

## Claim language (binding)

- The hard-gate result is "promising results on 78 hard development
  cases" — three errors do not establish a general confidence pattern,
  and error inspection does not prove absence of leakage.
- The pilot's claim scope is **conditional single-tool routing** — the
  review/missing-context set is evaluated separately and excluded from
  the six-tool one-vs-rest calibration; no general router validation is
  claimed.

## Sampling strata (per tool, per split)

| Stratum | Share | Definition |
|---|---|---|
| clear-cut | 40% | routing signal words present, unambiguous |
| near-boundary | 30% | phrasing adjacent to another tracked pair |
| implicit intent | 20% | correct tool recoverable only from intent |
| adversarial | 10% | signal words of the WRONG tool present |

- Language: 50% EN / 50% FR per tool per split (adjustable only before
  the freeze).
- Boundary pairs (each reported separately): analyze↔trend (deliberately
  retained at elevated share — the known weak boundary), analyze↔compare,
  analyze↔similar, similar↔discover, discover↔shortlist. Every pair
  receives cases in every tranche; per-pair counts are reported so no
  pair's oversampling can hide another's errors.
- Tranche 1 = 60+60 (10 per tool per split) with the strata scaled
  proportionally; tranches 2–6 add 540+540 only after tranche-1 checks
  pass.

## Prompt-example overlap audit (pre-freeze, blocking)

No calibration or held-out case may instantiate an example quoted in the
canonical scorer prompt (`prompts/tool_router_v0.1.json`) or the
production router prompt (`prompts/router_v0.4.j2`).

Procedure (`audit_overlap.py`, run before freeze):
1. Extract every quoted example string from both prompt files.
2. Normalize: lowercase, strip punctuation/accents, replace known
   player names with the placeholder `X`.
3. Normalize each dataset case the same way.
4. Flag any case whose normalized form matches a prompt example
   (exact or containment).
5. Flagged cases are reworded or excluded — the freeze refuses to run
   with flags present.

## Exact / near-duplicate split procedure (pre-freeze, blocking)

- **Exact duplicates**: case-insensitive, accent-folded,
  whitespace-normalized string equality. No duplicate within a split;
  none across splits.
- **Near-duplicates**: two cases sharing the key
  `(sorted player names, expected_tool, intent class, token signature)`
  where intent class ∈ {clear-cut, near-boundary, implicit, adversarial}
  and the token signature is the first 4 significant words of the
  normalized case (stopwords removed). The signature separates
  nameless cases — shortlist views and discover searches carry no
  player names, so their phrasing must differentiate them.
  Near-duplicates are permitted WITHIN a split (legitimate strata
  variation) but NEVER across calibration and held-out.
- `freeze_splits.py` computes both checks across
  calibration/heldout/dev/dev_hard/review sets and refuses to freeze on
  any cross-split violation.

## Freeze protocol (after adjudication, before ANY scoring)

1. Adjudicator (project owner) reviews and approves the labeled cases;
   disagreements are resolved or the case is dropped.
2. `freeze_splits.py` runs the overlap audit and duplicate checks,
   then writes `artifacts/freeze_manifest.json`:
   - sha256 of calibration and held-out dataset files
   - per-case split assignment and case hash
   - scorer prompt hash, labeling-guide hash, JEV model, budgets
3. `run_pilot.py` refuses to score unless the freeze manifest exists
   and every hash matches the files on disk.
4. Any post-freeze edit (dataset, prompt, guide, budget) invalidates
   the manifest — scoring stops.

## Review / missing-context set (separate, persistent)

`datasets/review_missing_context.json` — missing-context queries
("Is he improving?") and genuinely two-way requests. Evaluated by all
three arms (existing router, Jev argmax, Jev+cfar) with NO accuracy
judgment; the report surfaces confident missing-context failures
(Jev winner ≥ 0.90 on a case flagged missing-context) explicitly.
These cases never enter the six-tool calibration.

## Tranche-1 exit criteria (all must pass before 540+540)

1. Label agreement: adjudicator-approved labels recorded; disagreement
   rate reported.
2. Shared cache: all six route scorers read the same cached
   distributions (verified by call count = unique query count).
3. Text-level cfar validation: `calibrate_from_texts` +
   `validate_from_texts` run end-to-end on tranche-1 without errors;
   thresholds and validation summary produced (exploratory at this size).
4. Reporting pipeline: the full pilot report (arms, per-pair confusion,
   FA rates with exact CIs, coverage, review-set behavior) generates
   from tranche-1 data.
