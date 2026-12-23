# EXPLORATION PROTOCOL — prompt iteration and threshold behavior

**Status: PROPOSAL v2 — owner-authorized with edits. Pass 1 is capped
at 250 attempts; it does NOT start until the owner confirms this
protocol and the enforcement code.** Nothing here freezes anything,
scores held-out data, or touches production routing.

## 1. Purpose

Three questions the confirmatory pilot cannot answer:

- **E1 — calibration viability.** Does `cfar.calibrate_from_texts`
  on hosted Jev distributions produce sane per-tool thresholds
  (H1/H0 score separation) at all?
- **E2 — prompt sensitivity.** How do thresholds, coverage, and
  abstention move across versions of
  `prompts/tool_router_v0.2.json`?
- **E3 — precision.** What CI widths do 60-case splits produce?
  Input to the pre-registered tranche-2 sizing rule (round-3.1,
  ANALYSIS_PLAN.md). Tranche-1 carries no power-analysis
  precondition.

## 2. Data — 198 allowlisted queries

The 12 `dev_hard` "ambiguous" rows ARE the review set — scoring all
90 dev_hard rows would score the review set, contradicting this
protocol. They are EXCLUDED. The exploration allowlist is exactly:

| File | n | Use |
|---|---|---|
| `datasets/calibration.json` | 60 | cfar threshold calibration |
| `datasets/dev.json` | 60 | score inspection |
| `datasets/dev_hard.json` — `group == "hard"` ONLY | 78 | boundary behavior, saturation |
| **Total** | **198** | |

**Never scored in this track:** `heldout.json`, the review set (the
12 excluded dev_hard rows), and any tranche-2 pool. The runner
asserts the allowlist is disjoint from both held-out and review case
texts before anything runs.

The current calibration split is usable AS-IS here: the round-3
sibling and stratum findings affect confirmatory validity and
stratum-level reporting, not exploratory threshold behavior.
Round-3.1 fixes proceed in parallel for the confirmatory package.

## 3. Input snapshot and versioning

Round-3.1 edits the same dataset files in parallel. Before the first
hosted call of every pass, the runner hashes and snapshots:
this protocol, the three dataset files, the exploration runner,
`jev_client.py`, `tool_options.py`, and the installed cfar version.
Each pass records `(snapshot_sha, prompt_sha)`. **Prompt versions
are compared only within the same snapshot** — a dataset or code
edit starts a new snapshot generation, and cross-generation
comparisons are invalid.

## 4. Prompt iteration discipline

- The canonical prompt is `prompts/tool_router_v0.2.json`; every
  edit bumps its hash, which keys the exploration cache — each
  prompt version is a fresh, fully-logged scoring pass by design.
- Each run records: prompt version + sha256[:16], snapshot sha,
  model pin (`jev-1.16.0`), queries scored, per-tool thresholds,
  H1/H0 score summaries, coverage/abstention at the proposed
  targets, calls, retries, failures, tokens, estimated cost.
- Artifacts go to `artifacts/exploration/` and carry an
  `"exploratory": true` marker; they are never evidence for
  confirmatory claims.

## 5. Budget and abstention policy (PROPOSED)

- False-activation target: **0.05 per tool — a PROPOSAL.** Passes
  also report behavior at 0.10 and 0.02 for sensitivity; the owner
  picks the confirmatory target before tranche-2.
- cfar arm policy (unchanged): exactly one tool above threshold →
  select; zero or multiple → abstain. No fallback, ever.

## 6. Call accounting — persistent ledger, real caps

- **Persistent ledger** (`artifacts/exploration/ledger.json` +
  `attempts.jsonl`) survives across processes. **Every HTTP
  attempt is counted, including retries**, with a per-attempt
  record (query, prompt sha, outcome, tokens, cost).
- **Pre-attempt hard stop**: before each hosted attempt the runner
  checks the pass cap, the whole-track ceiling, and the checkpoint.
  Breach = SystemExit before the request is sent.
- **Pass 1 only: capped at 250 attempts** — a completely cold
  198-query pass plus limited retry headroom. **Every later pass
  requires an explicit owner authorization artifact**
  (`artifacts/exploration/pass_authorization.json`; template:
  `pass_authorization_TEMPLATE.json`) bound to the CURRENT prompt
  sha, the CURRENT snapshot sha (`python -m run_exploration
  --snapshot-only` prints both), its own attempt cap, a retry
  allowance, pricing rates, and a USD spending ceiling
  (owner requirements, 2026-12-23). The runner refuses any pass 2+
  attempt while a required field is missing, stale, or unbound;
  the USD ceiling is enforced pre-attempt and the spent amount is
  persisted per attempt. **No artifact, no calls.**
- **Whole-track ceiling: 1,500 attempts**, conditional on the
  ledger and checkpoint approval being in place.
- **Checkpoint at 500 attempts**: the runner stops and requires
  `artifacts/exploration/checkpoint_approval.json` (owner-created)
  before any further call.
- **Cost**: tokens are reported per attempt; estimated USD cost is
  computed from owner-supplied pricing rates
  (`PRICING` in `run_exploration.py` — currently unset). The pass-1
  spending ceiling IS the 250-attempt cap; a token-priced ceiling
  is set when the owner supplies rates.
- Retries are tolerated and LOGGED here (the confirmatory hard-stop
  accounting does not apply to exploration).
- `TYPESAFE_API_KEY` handling unchanged: environment only — never
  logged, cached, or echoed.

## 7. Cache discipline — separate root, warmth measured

- Exploration uses a **separate cache root** (`cache_exploration/`).
  The shared confirmatory cache is never read or written by this
  track.
- **Warmth is measured, not assumed**: before the first hosted call
  the runner records the actual cache misses across the 198
  allowlisted queries; the pass report reconciles expected misses
  against observed attempts. Pass 1 under a fresh root is expected
  to be fully cold (198 live calls + retries ≤ 250).

## 8. Held-out guard — mechanical, now

- **Input allowlist** (§2): only the 198 queries can be scored; the
  runner asserts every scored query is in the allowlist.
- **Pre/post-run cache checks**: no held-out query may have an
  exploration cache entry under ANY prompt version recorded in the
  ledger. Cache filenames are hashes and files contain only
  probabilities, so the cache check alone cannot prove held-out was
  never scored under an earlier prompt — therefore:
- **Per-attempt query log** (`attempts.jsonl`) is the primary
  proof: the post-run scan asserts no logged query is in the
  held-out or review sets.
- The confirmatory freeze (round-3.1) additionally refuses if any
  held-out query has an entry in EITHER cache root.

## 9. Statistics honesty

- Calibration coverage is **in-sample**; it is reported as such.
- Repeated prompt iteration on dev/dev_hard makes them **tuning
  data** — their accuracy numbers are diagnostics, not
  generalization estimates.
- Tranche-2 sizing uses **conservative, cluster-aware interval
  widths** (the widest observed, not the best-looking pass); the
  sizing rule is pre-registered in ANALYSIS_PLAN.md at round-3.1.

## 10. Claims (binding)

- Classification-only; no argument-generation claim.
- **Exploratory results are never recycled as held-out evidence.**
  Enforcement is mechanical (§8): held-out is never scored in this
  track, the attempt log proves it, and confirmatory inference uses
  fresh tranche-2 pools (540+540).
- No production routing change ships from exploratory results.

## 11. Owner guidance after pass 1 (2026-12-23)

Recorded owner decisions on "will more data help?" — yes, but
targeted data, not simply more complex queries:

1. **Offline estimator investigation FIRST, before any prompt
   softening.** compare/similar/shortlist show constant-zero H0
   scores with high H1 scores — estimator degeneracy despite
   excellent observed separation. trend has separated scores but
   too few tail exceedances; softening its probabilities is not the
   obvious fix. analyze and discover already produce thresholds,
   although their intervals are wide. Test estimator configuration,
   smoothing, and a nonparametric fallback offline before assuming
   prompt softening is necessary — softening could damage otherwise
   excellent ranking.
2. **Then collect fresh examples targeting natural failure modes**:
   near-boundary negatives that elicit nonzero H0 scores, varied H1
   cases, and adversarial examples. Do not author cases merely to
   make cfar stop failing.
3. **Tranche-2 sizing**: if tranche 2 remains balanced, 540 cases
   per split provides 90 H1 and 450 H0 cases per route —
   substantially better than the current 10 H1 / 50 H0.
4. **Chained queries** stay in a separate sequence dataset, not in
   this first-action classifier.
5. **Prompt v0.2** (post-pass-1 edit): the Yamal archetype contrast
   pair was added to the scorer prompt and rule 4 of the labeling
   guide (owner adjudication — see ADJUDICATION.md §9). Any pass run
   under v0.2 is a fresh, fully-logged scoring pass; pass-1
   comparisons across prompt versions are same-snapshot only (§3).
