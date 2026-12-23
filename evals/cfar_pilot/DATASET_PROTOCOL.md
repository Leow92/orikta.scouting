# Dataset protocol (frozen before tranche-1 authoring)

Governs the construction of the calibration/held-out datasets
(tranche 1 = 60+60; tranches 2+ = 540+540 each). Nothing in here may
change after adjudication without invalidating the freeze.

## Claim language (binding)

- The hard-gate result is "promising results on 78 hard development
  cases" — three errors do not establish a general confidence pattern,
  and error inspection does not prove absence of leakage.
- The pilot's claim scope is **conditional single-tool routing** — the
  review/missing-context set is evaluated separately and excluded from
  the six-tool one-vs-rest calibration; no general router validation is
  claimed.

## Cluster-first authoring (round-2 blocker 1 — binding)

The rejected fc39a3c4 datasets were row-aligned: calibration row i and
held-out row i tended to share tool, stratum, language, boundary, and
intent, so any per-row memorization pattern could pass per-pair checks.
Authoring is now **cluster-first**, in this order:

1. **Design the cluster taxonomy per tool BEFORE authoring any case.**
   A cluster is a (template intent, entity shape) pair — e.g.
   `cp-h2h` = head-to-head "who is better between two named players".
2. **Assign every cluster to exactly one split.** Cluster IDs are
   disjoint across calibration and held-out (audit-enforced:
   `cluster-overlap`). Sibling clusters — same underlying intent in
   both splits — must differ in phrasing family AND entity pool
   (e.g. cal `cp-h2h`, French "qui est le meilleur" verdicts, vs held
   `cp-choice`, English "which of the two should we pick" decisions).
3. **Assign entity pools per split BEFORE authoring.** No player name
   may appear in both splits in any role; no player may repeat a
   dev/dev_hard/reference player within the same tool (audit-enforced:
   `same-player-intent`, `ref-player-overlap` — partial overlaps
   count).
4. **Only then author cases into the assigned clusters.** A case may
   not migrate splits or clusters after authoring.
5. **No row alignment.** Calibration is ordered in tool blocks;
   held-out is sorted by (stratum, case text). The audit's mirroring
   check (2000 seeded permutations of held-out rows; flag if observed
   (tool, stratum, language, boundary) or tool-only matches exceed the
   null q99) blocks any aligned design.

## Sampling strata (split-level, not per-tool)

| Stratum | Split share | Definition |
|---|---|---|
| clear-cut | 24 (40%) | routing signal words present, unambiguous |
| near-boundary | 18 (30%) | phrasing adjacent to another tracked pair |
| implicit | 12 (20%) | correct tool recoverable only from intent |
| adversarial | 6 (10%) | signal words of the WRONG tool present |

Strata are balanced at the SPLIT level. Per-tool stratum distributions
are required to DIFFER between the splits (anti-mirroring); the
tranche-1 distributions are:

| tool | cal (cc/nb/imp/adv) | held (cc/nb/imp/adv) |
|---|---|---|
| analyze | 4/3/2/1 | 4/3/2/1 |
| compare | 4/3/2/1 | 4/3/2/1 |
| discover | 4/2/2/2 | 4/3/2/1 |
| similar | 4/4/1/1 | 4/4/2/0 |
| shortlist | 3/3/3/1 | 5/2/2/1 |
| trend | 5/3/2/0 | 3/3/2/2 |

- Language: 30 EN / 30 FR per split, 5 EN + 5 FR per tool per split.
- Boundary pairs (each reported separately, denominators from case
  `boundary` metadata): analyze↔trend, analyze↔compare,
  analyze↔similar, similar↔discover, discover↔shortlist,
  compare↔trend, compare↔shortlist (round-3.1 additions —
  H56/H57/H58 carried wrong pair labels; C45's disputed
  similar-discover label was nulled). Tranche-1
  tagged counts — cal 5/5/2/4/6 (+0/+0), held 6/3/2/3/5 (+2/+1).
  Adversarial
  borrowings differ across splits (cal analyze borrows compare
  vocabulary, held analyze borrows trend phrasing; cal trend carries
  zero adversarial cases, held two; cal sl borrows `cherche`, held sl
  borrows `compare`).
- Tranche 1 = 60+60 (10 per tool per split). Tranches 2+ add 540+540
  only after tranche-1 checks pass and the owner approves.

## Round-3.1 iteration-1 amendment (owner-ratified 2026-12-23, recorded BEFORE any freeze)

Scope change, recorded before any freeze or scoring — rules do not
change after results are seen:

1. **Objective defects fixed/excluded** (iteration 1): C35's
   args/text mismatch resolved; 8 high-similarity split migrations
   reworded (C50, C58, C43, C59, C27, H5, H26, H20); all 18
   template-exact rejected-round-2 reuses eliminated; H15 excluded
   (verbatim migration) with a fresh replacement. C45's boundary
   stays null (owner decision 2026-12-23).
2. **High-risk similarity rows** (seq ≥ 0.80 vs the rejected
   fixture) manually reviewed and recorded in
   `artifacts/round31_iteration1_report.json`; the remaining
   non-exact reuses are reported, non-blocking. A sensitivity
   analysis excluding the 5 affected clusters
   (an-adv-compare, an-rolefit, cp-fit, si-equivalent,
   tr-adv-analyse-fr) shows every tool retains ≥ 5 cases per split
   and all four strata remain represented — the design does not
   hinge on reuse-affected material.
3. **Strata re-adjudication**: a fresh blind review was obtained
   (isolated reviewer, no label exposure; prompt and response in
   `artifacts/strata_blind_review_prompt.txt`). 9 of 12 readings
   disagree with the current labels; they are recorded, NOT
   applied — applying them breaks the 24/18/12/6 balance and
   cascades into compensating edits. Owner ratification is an
   iteration-2 gate.
4. **Iteration-1 polishing stops here** (owner directive): no
   further rewording solely to make the package look cleaner.
   Remaining issues are versioned in `ITERATION2_BACKLOG.md` v1.

## Cluster taxonomy (tranche 1)

Calibration — 32 clusters, tool-block order:

| tool | clusters |
|---|---|
| analyze | an-report×2, an-sign×2, an-ceiling×2, an-rolefit, an-board×2, an-adv-compare |
| compare | cp-h2h×3, cp-fit×3, cp-implicit-contest×3, cp-adv-analyze |
| discover | di-leaderboard×2, di-rank, di-young-tracking, di-sentinel, di-batch, di-need×2, di-adv-analyze, di-adv-selection |
| similar | si-style×3, si-replacement×3, si-scoped×2, si-offers, si-adv-discover |
| shortlist | sl-add×2, sl-view×3, sl-clear×2, sl-implicit-add×2, sl-adv-search |
| trend | tr-progress×3, tr-decline×4, tr-implicit-change×2, tr-career |

Held-out — 31 clusters, sorted by (stratum, case):

| tool | clusters |
|---|---|
| analyze | an-level×3, an-doubt×2, an-strengths×2, an-profile-fit×2, an-adv-level |
| compare | cp-choice×3, cp-metric×3, cp-verdict×3, cp-adv-trend |
| discover | di-list×3, di-search×2, di-young-u21×2, di-dominant, di-grade, di-adv-evolution |
| similar | si-equivalent×3, si-proche×2, si-registre×3, si-scoped-proche×2 |
| shortlist | sl-view2×3, sl-clear2×2, sl-add-named, sl-add2, sl-implicit-add2, sl-view-named, sl-adv-compare2 |
| trend | tr-season-change×3, tr-career-window×3, tr-prime×2, tr-adv-self, tr-adv-analyse-fr |

Cluster IDs are disjoint across splits (audit-enforced). Sibling
clusters deliberately differ in phrasing family and language mix.

## expected_args conventions

- `analyze`/`trend`: `{"players": [full name as typed]}`.
- `compare`: `{"players": [name A, name B]}` — order as written.
- `similar`: `{"players": [name], "league": scope or null}` —
  replacement queries scoped to the named competition; transfer-market
  phrasing → `"Big 5"`.
- `discover`: `{"criteria": {position (ENGLISH, normalized), league,
  club, max_age, top_n, rank_by}}` — nulls explicit. **`top_n: null`
  means the router default (5, `router_v0.4.j2`)** — a count is
  recorded only when the query states one.
- `shortlist`: `{"operation": "add"|"view"|"clear", "players": […],
  "list_name": …}` — `list_name` always present; named lists must be
  supported vocabulary. Both splits cover all three operations with
  different distributions (cal 4 add / 4 view / 2 clear; held 3 add /
  5 view / 2 clear).

## Review / missing-context set (separate, persistent)

`datasets/review_missing_context.json` — missing-context, chained,
and two-way queries. **Flags are independent booleans**
(`missing_context`, `chained`, `two_way`), NOT a mutually exclusive
`kind`: a case can be missing-context AND two-way at once. Chained
cases record `first_tool` (the first tool of the planned chain).
Tranche-1 counts: 8 missing_context / 1 chained / 4 two_way. Evaluated
by all three arms with NO accuracy judgment; the report surfaces
confident context failures (winner ≥ 0.90 on a missing-context or
chained flag) explicitly. These cases never enter the six-tool
calibration.

## Blocking audit (pre-freeze: `audit_datasets.py`)

`audit_datasets.py` is the single blocking audit (the deleted
`audit_overlap.py` is superseded). It must return 0 findings before
freeze. Checks:

- **Slot normalization with word boundaries** — player/league/slot
  names are replaced behind `(?<!\w)…(?!\w)` guards so real vocabulary
  is never corrupted (Rice/price, Son/season, Raya/Rayan).
- **Exact templates** — slot-normalized equality across splits.
- **Near-duplicates** — cross-split: seq ≥ 0.70 OR jac ≥ 0.55; vs
  dev/dev_hard/review references: seq ≥ 0.78 OR jac ≥ 0.65 (applied
  per metric); within-split near-dups also flagged.
- **Same-player overlaps** — same player + same tool across splits
  (`same-player-intent`, partial roster overlaps count) and vs
  references (`ref-player-overlap`).
- **Prompt-template variants** — cases instantiating a query example
  quoted in the scorer prompt or the production router prompt.
  Extractor is query-examples-only: quoted strings followed by a
  non-quote (router `"…" →` mappings); translation hints (e.g.
  `"défenseurs centraux" → "center back"`) are NOT query examples.
- **Mirrored design** — permutation null on row alignment (see
  cluster-first rule 5).
- **Cluster checks** — every case carries a cluster ID
  (`cluster-missing`); no cluster appears in both splits
  (`cluster-overlap`).
- **Candidate-pair report (owner-ratified, round 3)** — automatic
  blockers are unchanged (exact normalized duplicates,
  same-player-intent, ref-player-overlap, cluster-overlap, mirrored
  design). In addition the audit emits every cross-split pair with
  slot-normalized seq in [0.55, 0.70) as a CANDIDATE — 26 on the
  current datasets, a bounded workload — for owner disposition
  (reword / accept-as-coverage) recorded in the audit artifact before
  freeze. Candidates are not findings; neither reviewer holds a
  semantic veto. The normalization code and its inputs
  (`audit_datasets.py` + the dataset files) are pinned by hash in
  the freeze manifest.
- Intentional review↔dev_hard reuse is recorded as a documented
  exemption, not a finding.

## Freeze protocol (after adjudication, before ANY scoring)

1. The owner adjudicates this package and flips the ADJUDICATION.md
   status line away from `resubmission`.
2. The owner creates `artifacts/owner_approval.json` —
   `{"approved_by": …, "adjudication_sha256": <sha256[:16] of the
   FINAL ADJUDICATION.md>, …}`. The pilot cannot freeze itself; an
   approval referencing a different adjudication document is stale and
   refused.
3. `freeze_splits.py` refuses on resubmission status, refuses without
   a matching owner approval, runs the blocking audit, then writes
   `artifacts/freeze_manifest.json`: sha256[:16] of calibration,
   held-out, labeling guide, dataset protocol, ANALYSIS_PLAN.md,
   ADJUDICATION.md, and the owner-approval artifact; per-case split
   assignments and case hashes; scorer prompt hash; JEV model;
   budgets.
4. `run_pilot.py` refuses to score unless the freeze manifest exists
   and every hash matches the files on disk.
5. Any post-freeze edit (dataset, prompt, guide, protocol, plan,
   adjudication, approval artifact, budget) invalidates the manifest —
   scoring stops.

## Tranche-1 exit criteria (all must pass before 540+540)

1. Label agreement: adjudicator-approved labels recorded; disagreement
   rate reported.
2. Shared cache: all six route scorers read the same cached
   distributions — live calls are predicted from a start-of-run cache
   snapshot and any mismatch hard-stops the pilot.
3. Text-level cfar validation: `calibrate_from_texts` +
   `validate_from_texts` run end-to-end on tranche-1 without errors;
   thresholds and validation summary produced (exploratory at this
   size). Validation must positively verify non-contamination, scorer
   identity, and every route — anything else stops the pilot.
4. Reporting pipeline: the full pilot report (arms with exact CIs and
   cluster bootstrap, per-pair boundary confusion, FA rates with exact
   CIs, coverage, pairwise McNemar+Holm, review-set behavior) generates
   from tranche-1 data.
