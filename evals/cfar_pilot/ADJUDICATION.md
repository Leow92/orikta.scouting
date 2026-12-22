# ADJUDICATION — tranche-1 resubmission log

Responds to the REJECT adjudication of commit `3c01ea5` (branch `cfar-spike`):
5 blocking findings + 9 code blockers, full resubmission required.

**Status: resubmission. Not frozen, not calibrated, not scored.**
`freeze_splits.py` runs only after this package is re-adjudicated and
approved. Nothing here changes production routing.

Case IDs below refer to positions in the CURRENT dataset files
(`C01`–`C60`, `H01`–`H60`). `REVISED from NNN` / `REPLACES NNN` notes
inside the JSON refer to the numbering in the rejected commit
`3c01ea5`; positions shifted during reauthoring (the heldout discover
block was reordered), so old and new numbers do not align.

---

## 1. Blocking findings → resolutions

| # | Finding | Resolution |
|---|---------|------------|
| 1 | Split contamination: exact template pairs C22/H22, C26/H26, C31/H31, C52/H52; same-player overlaps C25/H21, C33/H37; dev-template reuse C22/C32/H22 | Both splits fully reauthored, then swept by the new blocking audit (`audit_datasets.py`): slot-normalized exact templates, same-player same-tool cross-split, near-dup cross-split (seq ≥ 0.70 / jac ≥ 0.55), near-dup vs dev/dev_hard/review (seq ≥ 0.78 / jac ≥ 0.65), prompt-template variants. Final state: **0 findings**; 12 intentional review↔dev_hard reuses recorded (documented exemption). |
| 2 | 15 exclusions (unsupported windows, entity-ambiguous names, mechanically-failing cases) | All replaced — see §3 (REPLACES rows). |
| 3 | 17 revisions (injury/transfer windows → season windows, attribute filters removed, ambiguous entities replaced) | All applied — see §3 (REVISED rows). |
| 4 | Boundary taxonomy invalid (no-name similar-discover tags, missing stratum/boundary fields) | Rebuilt: every case carries `stratum` + `boundary`; no-name similar-discover tags eliminated (re-tagged discover-shortlist via list-flavor rewording, or re-stratified); analyze↔similar pair added to `BOUNDARY_PAIRS` in `run_pilot.py` and `run_hard_gate.py`. |
| 5 | 51 incomplete arg records | Completed: discover — all 6 criteria keys explicit (incl. nulls); shortlist — `list_name` always; similar — explicit `league` (null or scoped). |
| 5b | Review set undercounts missing-context | Reclassified: 8 missing_context / 3 two_way / 1 chained (was 4/8/0) — see §3 review rows. |

## 2. Code blockers → resolutions

| # | Blocker | Resolution (all in `run_pilot.py` unless noted) |
|---|---------|--------------------------------------------------|
| 1 | Budget language implying a standard | Exploratory-only language everywhere; `TARGET_PFA` commented as exploratory; no system-wide guarantee claimed |
| 2 | cfar calls without `prompts=` / `scorer_identity=` | `SCORER_IDENTITY` passed to both `calibrate_from_texts` and `validate_from_texts` with `prompts=`; `manifest.verify_identity(strict=True)` must return empty |
| 3 | Freeze verification incomplete | `_verify_freeze()` checks calibration/heldout/labeling-guide/protocol/**adjudication** hashes + prompt hash + model pin + budgets; `freeze_splits.py` writes `adjudication_sha256` |
| 4 | Latency grouping conflated arms | Cold/warm/router latency separated, p50/p95/p99 |
| 5 | Metrics hid per-tool results | `joint_correctness`, `accepted_precision`, `coverage`, per-tool coverage + correctness, exact Clopper-Pearson CIs |
| 6 | Confusion matrix missing `other` | `other` column included |
| 7 | Boundary report missing denominators | Per-pair denominators in `_boundary_report` |
| 8 | Shared-cache call count unverified | Cache call-count check (one request per query) |
| 9 | README described the pre-adjudication workflow | Rewritten for the adjudicated 60+60 tranche workflow |

## 3. Changed-case log

Provenance is also embedded per case in the `notes` field of each JSON.

### Calibration (actions relative to 3c01ea5)

| ID | Action | Summary |
|----|--------|---------|
| C05 | REPLACES | uncertain "at his peak" → current-level framing, named player |
| C13 | REVISED | season-relative, no transfer-point window |
| C14 | REVISED + REWORD | season-over-season phrasing; "saison par saison" template collided with H14 and dev:14 |
| C17 | REVISED + REWORD | season window; "Has X's Y dropped across the last two seasons" template collided with H17 |
| C22 | REPLACES | "Qui est le meilleur entre" template collided with H22 and dev:22 |
| C25 | REVISED | player swap removes C25/H21 same-player overlap |
| C26 | REPLACES | "Est-ce que X est plus fiable que Y" template collided with H26 |
| C30 | REWORD | "Analyse la différence entre X et Y" template collided with dev_hard:29 (kept adversarial `analyse` + two players) |
| C31 | REPLACES | "cut from the same cloth as" template collided with H31 |
| C32 | REPLACES | "Des joueurs similaires à" template reused dev:36 |
| C33 | REVISED | player swap removes C33/H37 Rice overlap |
| C34 | REWORD | "Qui ressemble à X en L" template collided with H34 and dev:34 |
| C36 | REVISED | attribute filter removed — similar cannot filter attributes |
| C37 | REVISED | attribute filter removed |
| C38, C39 | ARG FIX | replacement with no competition → league Big 5 per router prompt |
| C41, C42, C44 | REVISED | prompt-template variants reworded; rank_by made explicit (goals) |
| C43 | REWORD | "les meilleurs X de L" was a dev:43 template and a prompt-template variant |
| C45 | REVISED + REWORD | list-flavor boundary; "a list of the best X in the Big 5" template collided with H44 |
| C46 | REVISED + REWORD | pace filter removed; "défenseurs centraux" is a prompt-taught phrase (router_v0.4.j2:19) and collided with H49 |
| C47 | REVISED | "emerging" → supported criteria; boundary re-tagged |
| C49 | REVISED | attribute ranking → grade ranking; "championnat anglais" ambiguity → explicit league |
| C50 | REPLACES + REWORD | adversarial `analyse` + unnamed group → discover; "les meilleurs X de L" prompt-template variant |
| C51 | REWORD | "X goes on my shortlist" template collided with H51 and dev's "Who's on my shortlist?" |
| C52 | REPLACES + REWORD | "dans mes favoris" tail collided with dev_hard's "Retiens Saliba dans mes favoris" |
| C54 | REWORD | "wipe my shortlist" template collided with H51 and dev's "Clear my shortlist" |
| C55 | REPLACES + REWORD | date filter unsupported; "open/show my saved list" template collided with H53 |
| C57 | REPLACES | position filter unsupported by the view operation |
| C58, C59 | REPLACES | names now in the query — old no-name implicit adds failed mechanically |
| C60 | REPLACES | adversarial `cherche` + memory intent; old case was chained |

### Heldout (actions relative to 3c01ea5)

| ID | Action | Summary |
|----|--------|---------|
| H01 | REWORD | "full report on X" template collided with C01 |
| H04 | REWORD | player swap (Bowen → Lautaro) — Bowen analyze overlapped C05 (same-player-intent class) |
| H13, H17, H18 | REVISED | season-relative, no transfer/injury/competition windows |
| H14 | REWORD | "saison par saison" collided with C14 and dev:14; "Comment X a-t-il évolué" with dev — career-to-now progression window |
| H21 | REVISED | player swap removes C25/H21 overlap |
| H22 | REPLACES | "Qui est le meilleur entre" template collided with C22 and dev:22 |
| H26 | REPLACES + REWORD | "lequel est le plus X" collided with C22; "X ou Y : qui … le plus Z" with C26 |
| H27, H29, H30, H35 | REVISED | entity-ambiguous David/Kim replaced |
| H31 | REPLACES | "cut from the same cloth as" template collided with C31 |
| H32 | REWORD | "des X similaires à Y" template collided with dev:32 |
| H33 | REWORD | "find X close to Y in L" template collided with C33 |
| H34 | REWORD | "Qui ressemble à X en L" template collided with C34 and dev:34 |
| H36 | REVISED + REWORD | attribute filter removed; "dans le registre de X" template collided with C37 |
| H37 | REVISED | player swap removes C33/H37 overlap |
| H38 | ARG FIX | league Big 5 |
| H39 | REVISED + ARG FIX | entity-ambiguous Kim replaced; league Big 5 |
| H40, H41, H42 | REVISED (+ REWORD on H41) | prompt-template / dev-template variants reworded; rank_by explicit (assists) |
| H43 | REWORD | "Top N Xs in L" template collided with dev:43 |
| H44–H47 | REVISED | list-flavor boundaries; attribute filters removed; competition ambiguity → explicit league (old H44/H45/H46/H47 numbering — block reordered) |
| H46 | RESTRATIFIED | "holding midfielders" is a position leaderboard → clear-cut, boundary null; the similar-discover tag required a named player (pair covered by H35/H37); restores the 24/18/12/6 strata |
| H48 | REPLACES | set-piece criterion unsupported; league default conflict |
| H49 | REVISED + REWORD | grade ranking default; "défenseurs centraux" prompt-taught; "les mieux notés" collided with C49 |
| H50 | REPLACES | adversarial `analyse` + unnamed group → discover |
| H51 | REWORD | "put X on my shortlist" template collided with C51, C54 and dev shortlist cases |
| H52 | REPLACES | "Ajoute X à ma liste" template collided with C52 |
| H53 | REWORD | "show/open my saved list" template collided with C53 and C55 |
| H55, H56, H57 | REPLACES | date/position filters and undefined memory signals unsupported by the view operation |
| H58, H59 | REPLACES | names now in the query |
| H60 | REPLACES | adversarial `trouve` + memory intent; old case was chained |

### Review set (`review_missing_context.json`)

| Case | Action | Summary |
|------|--------|---------|
| "Compare the top two" | two_way → **chained** | production router prompt plans discover first, then compare on returned names — a multi-tool chain, not single-tool ambiguity |
| "Best replacement for our injured striker" | two_way → **missing_context** | missing piece is WHICH striker (prior-turn context), not the tool choice |
| "The usual suspects in Ligue 1" | two_way → **missing_context** | "usual suspects" presupposes a prior list/observation |
| "On garde qui, pour finir ?" | two_way → **missing_context** | "keep WHO" presupposes a prior candidate list; no tool callable without context |
| "Montre-moi le meilleur, en version courte" | two_way → **missing_context** | "le meilleur" has no referent |

Final counts: 8 missing_context / 3 two_way / 1 chained.

## 4. Audit correctness fixes (this resubmission)

Two bugs were found in `audit_datasets.py` while running it against the
reauthored datasets. Both are correctness fixes to match the audit's
documented design — thresholds and detection classes are unchanged:

1. **Slot markers were stripped.** `norm()` inserted `P`/`L`/`S`/`N`
   placeholders, then the final regex `[^a-z0-9 ]+` deleted them —
   entities were removed instead of slotted, inflating SequenceMatcher
   ratios between unrelated short queries (e.g. "Le meilleur de
   Lacazette, est-ce passé ?" vs "Les meilleurs milieux de Ligue 1 pour
   un bloc bas" at 0.67 — unrelated intents). Fix: the final regex keeps
   the slot markers. Verified: the C22/H22 template class still collides
   at 1.00; the unrelated pair drops to 0.58.
2. **Reference thresholds applied to the wrong metric.** The reference
   check compared `max(seq, jac)` against both thresholds, making the
   0.78 seq threshold dead code — everything flagged at 0.65. Fix:
   per-metric application (seq ≥ 0.78 OR jac ≥ 0.65), as documented.
   Cross-split logic unchanged (seq ≥ 0.70 OR jac ≥ 0.55).

Effect: 58 findings (with false positives) → 35 true-positive findings
→ 28 case rewords (§3 REWORD rows) → **0 findings**. The audit is
blocking-by-design; `freeze_splits.py` now calls it instead of its old
inline checks, which returned "clean" on the rejected datasets
(`audit_overlap.py` deleted — superseded).

3. **Freeze-manifest schema disagreement** (found by the regression
   tests, §6): `freeze_splits.py` stored the full 64-char sha256 for
   calibration/heldout while `run_pilot._verify_freeze` compares
   `[:16]` — the freeze could never verify. All manifest hashes now
   use the uniform `[:16]` convention, and a test proves
   `build_manifest()` ↔ `_verify_freeze()` agree end-to-end against a
   throwaway manifest (the real `artifacts/` dir is never touched).

## 5. Disagreement / interpretation record

- **Review-set numbering.** The reclassification plan referenced R-numbers
  that did not match file positions; reclassification was done by case
  text. The 8/3/1 target required five flips, not four: "On garde qui,
  pour finir ?" was additionally flipped to missing_context (no tool is
  callable without the prior candidate list — the ambiguity is context,
  not tool choice).
- **H46 re-stratification.** The reauthored heldout had strata 23/19/12/6
  (protocol: 24/18/12/6) — a reauthoring bug caught by the invariant
  check after the rewords. "Who are the top holding midfielders in
  Ligue 1?" is a position leaderboard; its similar-discover tag was the
  invalid one (similar-discover needs a named player; the pair stays
  covered by H35/H37).
- **"Défenseurs centraux" treated as prompt-taught.** `router_v0.4.j2:19`
  explicitly teaches the translation "défenseurs centraux" → "center
  back", so dataset cases using that phrase are prompt-template
  variants (the C42/C44 class). Cases reworded to "arrières centraux" /
  "dans l'axe". If the adjudicator considers the normalization hint
  non-exemplary, C46/H49 can revert — the audit flag would need a
  documented exemption instead.
- **Within-split near-duplicates are not flagged** by the audit (only
  exact templates within cal ∪ held). The adjudication's blocking
  findings covered cross-split pairs and reference-set reuse; two
  within-cal cases share generic discover vocabulary ("the best young
   X") but match no reference case. Flag if this class should also
  block.
