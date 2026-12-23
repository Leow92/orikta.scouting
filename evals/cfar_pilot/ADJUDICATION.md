# ADJUDICATION — tranche-1 round-3 resubmission log

Responds to the REJECT adjudication of commit `fc39a3c4` (the round-2
resubmission): 5 blocking findings — (1) row-aligned splits requiring
full cluster-first reauthoring, (2) audit fixes, (3) arg/label fixes,
(4) runner fixes, (5) freeze governance.

**Status: resubmission. Not frozen, not calibrated, not scored.**
`freeze_splits.py` refuses while this status line says resubmission
and requires an owner-approval artifact; nothing here changes
production routing. No live API call was made while preparing this
package.

---

## 1. Blocking findings → resolutions

| # | Finding | Resolution |
|---|---------|------------|
| 1 | Splits row-aligned (tool/stratum/language/boundary/intent patterns per row); reference contamination H04/H28/H37; 8 partial player overlaps | Both splits **reauthored cluster-first** (§2): 32 cal vs 31 held clusters, IDs disjoint; fresh disjoint player pools (the 32 forbidden reference players extracted and excluded); no row alignment — cal ordered in tool blocks, held sorted by (stratum, case); mirroring permutation check passes (observed 1 tuple match vs null q99 = 5; 9 tool matches vs q99 = 17). Round-3.1 correction: "fully reauthored from scratch" was overstated — the audit's rejected-reuse report (round 3.1) measures 18 template-exact reuses of rejected round-2 phrasing (8 literal-exact), all requiring recorded owner dispositions before freeze |
| 2 | Audit: word-boundary normalization corruptions (Rice/price, Son/season, Raya/Rayan), partial player overlap missed, "défenseurs centraux prompt-taught" rationale REJECTED, DATASET_PROTOCOL stale | `audit_datasets.py` **fully rewritten** (§3) with word-boundary slotting, partial-overlap detection, a query-examples-only prompt extractor (translation hints excluded), a mirrored-design permutation null, and cluster checks; DATASET_PROTOCOL.md rewritten to match reality (§6) |
| 3 | C48 unsupported criterion, H44 attacking midfielder, H52/H54 named lists, top_n default undocumented, shortlist clear missing in held-out, review set needs independent flags + 6 case decisions | All 120 cases reauthored against supported vocabulary; `top_n: null` = router default 5 documented; shortlist ops covered in both splits (cal 4 add/4 view/2 clear, held 3 add/5 view/2 clear); review set re-flagged as independent booleans, 8 missing_context / 1 chained / 4 two_way, all 6 adjudicated case decisions applied (§4) |
| 4 | Runner: boundary denominators, missing CIs, unverified cache count, unseeded sampling, no comparative statistics, budget language, hash-marker prompts, no validation postconditions | `run_pilot.py` **rewritten** with all 8 fixes (§5) |
| 5 | Freeze governance: no owner-approval artifact, ANALYSIS_PLAN.md unhashed, resubmission could freeze, budget "approved" language, tranche-2 540+600 | Owner-gated freeze (§7): approval artifact required and hash-pinned, ANALYSIS_PLAN.md hashed into manifest and verified at scoring, resubmission status refuses freeze, budget = PROPOSED everywhere, tranche-2 = 540+540 |

## 2. Reauthoring design (finding 1)

Both splits were authored under the cluster-first protocol now
codified in DATASET_PROTOCOL.md (round-3.1 correction: not "from
scratch" — 18 template-exact reuses of rejected round-2 phrasing
survived into round 3 and are owner-dispositioned before freeze):

1. **Cluster taxonomy designed before any case** — a cluster is a
   (template intent, entity shape) pair. Calibration holds 32 clusters,
   held-out 31, with **disjoint cluster IDs** (audit-enforced).
   Sibling intents appear in both splits only as different clusters
   with different phrasing families (cal `cp-h2h` French
   head-to-head verdicts vs held `cp-choice` English selection
   decisions; cal `tr-decline` vs held `tr-season-change`).
2. **Entity pools assigned per split before authoring** — the 32
   reference players flagged by the round-2 adjudication were
   extracted and banned; no player appears in both splits in any
   role, and no player repeats a reference-set player within the
   same tool. Partial roster overlaps count (audit-enforced).
3. **No row alignment** — calibration is ordered in tool blocks;
   held-out is sorted by (stratum rank, case text). Per-tool stratum
   distributions differ across splits by design (cal tr 5/3/2/0 vs
   held tr 3/3/2/2; cal sl 3/3/3/1 vs held sl 5/2/2/1; etc.), while
   each split keeps the 24/18/12/6 split-level strata and 5 EN + 5 FR
   per tool.
4. **Adversarial-borrowing tension, documented.** Adversarial cases
   must borrow the wrong tool's signal vocabulary — that is their
   definition — so cal and held adversarial cases inevitably share
   borrowed-verb *intents* where both splits carry adversarial cases
   for a tool. The design keeps the borrowings non-parallel: cal
   analyze borrows compare vocabulary (EN), held analyze borrows
   trend phrasing; cal trend carries zero adversarial cases, held
   two; cal discover two, held one; cal similar one, held zero; cal
   shortlist borrows `cherche`, held shortlist borrows `compare`.
   The mirroring permutation null verifies the borrowing patterns do
   not align row-wise.
5. **Audit evidence.** Final state: **0 findings**; mirroring
   observed 1 (tuple) vs null q99 = 5 and 9 (tool-only) vs q99 = 17;
   all invariants hold (10/tool, 30/30 EN/FR, 24/18/12/6 per split,
   disjoint clusters, disjoint player pools in all three
   directions).

## 3. Audit rewrite (finding 2)

`audit_datasets.py` was rewritten from scratch; the rejected
fc39a3c4 datasets are kept as a **negative control**
(`tests/fixtures/cfar_rejected_round2/`) and the regression suite
proves the audit reproduces the adjudication's own evidence against
them: **143 findings**, including exactly **8 same-player-intent**,
**7 ref-player-overlap**, mirrored tuple matches **50 vs null q99
of 5**, tool-only matches **60 vs q99 of 17**.

Changes:

- **Word-boundary slotting.** Names are replaced behind
  `(?<!\w)…(?!\w)` guards, longest-first. "Rice" no longer eats
  "price", "Son" no longer eats "season", "Raya" no longer eats
  "Rayan" — each corruption class has a regression test with the
  exact expected normalization.
- **Partial player overlap.** Same-player-intent now fires on ANY
  shared player (the round-2 audit missed one-player overlaps in
  two-player rosters).
- **Reference check per metric.** seq ≥ 0.78 OR jac ≥ 0.65 applied
  per metric (the round-2 bug applied `max(seq, jac)` to both,
  making 0.78 dead code).
- **Query-examples-only prompt extractor.** The "défenseurs centraux
  prompt-taught" rationale was REJECTED by the adjudication; the
  extractor now takes quoted strings followed by a non-quote
  (router `"…" →` mappings) — translation hints are not query
  examples. 49 query examples extracted from the two prompts.
- **Mirrored-design permutation null.** 2000 seeded permutations
  (seed 20241222) of held-out rows; flags when observed
  (tool, stratum, language, boundary) or tool-only row matches
  exceed the null q99. This is the check that makes row-aligned
  splits impossible to freeze.
- **Cluster checks.** `cluster-missing` (every case must carry a
  cluster ID) and `cluster-overlap` (no cluster in both splits).
- **Within-split near-duplicates** now flagged (round-2 decision:
  non-blocking but must be visible; handled statistically via the
  cluster bootstrap, §5).

## 4. Review set (finding 3)

`review_missing_context.json` rewritten with **independent boolean
flags** (`missing_context`, `chained`, `two_way`) instead of a
mutually exclusive `kind`; chained cases record `first_tool`. All six
adjudicated case decisions applied:

| Case | Decision |
|------|----------|
| "Who's better: Doué or the best young winger in Ligue 1?" | chained, `first_tool: discover` (router plans discover then compare) |
| "Best replacement for our injured striker" | missing_context AND two_way — flags coexist |
| "Cherki vs his own hype" | two_way (compare/trend/analyze all arguable — a single kind hid this) |
| "On garde qui, pour finir ?" | missing_context (ACCEPTED round-2 decision — no tool callable without the prior list) |
| "Compare the top two" | missing_context, NOT chained (discover unreliable offline before compare) |
| "The usual suspects in Ligue 1" | two_way (idiomatic discover reading possible) |

Final counts: **8 missing_context / 1 chained / 4 two_way**.

## 5. Runner rewrite (finding 4)

`run_pilot.py` rewritten with all eight round-2 code blockers:

1. **Boundary report from metadata** — denominators from case
   `boundary` fields (not expected-tool membership); pair
   confusions (a→b / b→a) reported separately from other wrong
   predictions.
2. **All promised CIs** — Clopper-Pearson on joint correctness,
   coverage, accepted precision, and per-tool joint correctness
   (k/n_own).
3. **Hard-stop cache accounting** — live calls predicted from a
   start-of-run cache snapshot over all unique queries; any
   mismatch (retry, leak, unexpected call) stops the pilot before
   the report is written.
4. **Seeded randomization** — seed 20241222: cold sample
   (`rng.sample`, not first-5), arm evaluation order (recorded in
   the report), per-query warm timings for Jev p50/p95/p99.
5. **Comparative statistics** — exact McNemar on all 3 pairwise arm
   comparisons with Holm-Bonferroni correction; cluster bootstrap
   CIs (2000 replicates) with effective sample size = cluster
   count, attached to every arm.
6. **Budget language** — 0.05/tool is a PROPOSAL pending owner
   approval everywhere (constants, report, prints);
   `over_budget` is adjudication input, not a self-applied failure.
7. **Canonical prompt content** — cfar receives the full sorted-JSON
   prompt content via `canonical_prompt_content()`; the file hash
   is recorded separately in the manifest.
8. **Validation postconditions** — `contaminated is False`,
   `identity_checked`, `unverified_routes == []`, or the pilot
   stops.

## 6. Documentation reconciliation (finding 2)

- **DATASET_PROTOCOL.md** rewritten: cluster-first authoring rules,
  the full tranche-1 cluster taxonomy per split, split-level strata
  with the differing per-tool distributions, `top_n: null` = router
  default 5, shortlist operation coverage, the review flags schema,
  the audit's check/threshold table, 540+540 tranches. All
  `audit_overlap.py` references removed (the module was deleted in
  round 2; `audit_datasets.py` is the single blocking audit).
- **ANALYSIS_PLAN.md** updated: budget = PROPOSED, owner-gated
  freeze, validation postconditions, cache accounting, seeded
  randomization, cluster bootstrap + effective n + Holm
  multiplicity, boundary metadata, flags schema, 540+540.
- **README.md** updated: round-3 status, proposed-budget language,
  owner-approval step in the workflow, 540+540.

## 7. Freeze governance (finding 5)

- `freeze_splits.py` **refuses** while ADJUDICATION.md's status line
  says `resubmission` — the pilot cannot freeze itself.
- Freezing requires `artifacts/owner_approval.json`, created by the
  owner, whose `adjudication_sha256` must match the CURRENT
  ADJUDICATION.md — an approval cannot be reused across adjudication
  edits.
- The manifest now hashes ANALYSIS_PLAN.md
  (`analysis_plan_sha256`) and the owner-approval artifact itself
  (`owner_approval_sha256`); `run_pilot._verify_freeze` pins both at
  scoring time.
- Budget language everywhere: **proposed**, not approved.
- Tranche-2 is **540+540** (the 540+600 figure is retired).

## 8. Disagreement / interpretation record

- **"Défenseurs centraux" as prompt-taught** — REJECTED by the
  round-2 adjudication. The extractor no longer treats translation
  hints as query examples; the reauthored cases avoid the phrase
  anyway ("arrières centraux" / "dans l'axe").
- **Within-split near-duplicates** — adjudicated non-blocking but
  must not be invisible: the audit now flags them, and the cluster
  bootstrap + effective-n reporting handle them statistically.
- **H46-style re-stratification** — the round-2 fix (23/19/12/6 →
  24/18/12/6) was a patch on a row-aligned design; round 3 makes it
  impossible by construction (per-tool stratum distributions are
  assigned per split before authoring and differ across splits).
- **Adversarial-borrowing tension** — unavoidable shared intents
  between cal and held adversarial cases are documented in §2.4
  rather than hidden; the mirroring null is the arbiter.
- **"On garde qui, pour finir ?"** — kept as missing_context per the
  accepted round-2 decision.

## 9. Exploration-track owner adjudication (2026-12-23)

- **"Un Yamal pour notre équipe, ça existe ?" (dev_hard) → `similar`
  — the label stands.** "Un Yamal" uses Yamal as an archetype, and
  "ça existe ?" asks whether another player matching that profile
  exists; it is not asking whether Yamal himself fits the team. Rule
  4; consistent with the existing "Find me the next Bellingham"
  label. The pass-1 `analyze` prediction remains a model error.
- The contrast pair was added to the scorer prompt (v0.1 → v0.2) and
  rule 4 of the labeling guide, because the earlier "one named player
  = analyze" wording was ambiguous:
  - "Un Yamal pour notre équipe, ça existe ?" → `similar`
  - "Yamal est-il le bon profil pour notre équipe ?" → `analyze`
- The pass-1 offline report was ACCEPTED as the exploratory record
  (annotations: analyze @ PFA 0.05 is over target — reference PFA
  0.06 > 0.05; trend's failure class is tail extraction despite
  separated scores, not constant-H0 saturation). Acceptance does not
  authorize the original run, validate generalization, or authorize
  pass 2.

## 10. Round-3.1 iteration-1 amendment (2026-12-23)

The owner amended the round-3.1 scope openly, BEFORE any freeze:
objective defects (C35 args, 8 high-similarity migrations, all 18
template-exact reuses, H15 verbatim migration) were fixed or
excluded; high-risk similarity rows were manually reviewed; a
sensitivity analysis excluding the 5 affected clusters shows the
design does not hinge on reuse-affected material; a fresh blind
strata review was obtained (9/12 disagreements recorded, NOT
applied — owner ratification pending). Iteration-1 dataset
polishing is CLOSED; remaining issues are versioned in
`ITERATION2_BACKLOG.md` v1, and the exploratory iteration-1 report
with limitations lives at
`artifacts/round31_iteration1_report.json`. The amendment is
recorded in DATASET_PROTOCOL.md. Nothing here is freeze-valid.
