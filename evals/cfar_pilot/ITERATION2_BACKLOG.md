# ITERATION 2 BACKLOG — round-3.1 confirmatory package

**Version: v1 (2026-12-23).** Open issues remaining after round-3.1
iteration 1 (see `artifacts/round31_iteration1_report.json` for the
full exploratory report, limitations, and sensitivity analyses).
Iteration-1 dataset polishing is CLOSED per owner directive; nothing
below is rewording-for-cosmetics. Freeze remains gated on the items
marked [FREEZE-GATE].

## Owner decisions required

1. [FREEZE-GATE] **Candidate-pair dispositions** — 17 cross-split
   pairs (seq [0.55, 0.70)) await dispositions in
   `artifacts/candidate_dispositions.json` (template with current
   ids: `candidate_dispositions_TEMPLATE.json`; pair texts in
   `artifacts/audit_datasets.json`).
2. [FREEZE-GATE] **Strata re-adjudication ratification** — the fresh
   blind review (provenance in
   `artifacts/strata_blind_review_prompt.txt`) disagrees with 9 of 12
   current labels (C19→near-boundary, C20→clear-cut,
   C36→near-boundary, H45→clear-cut, H46→near-boundary,
   H48→clear-cut, H51→clear-cut, H52→clear-cut, H53→adversarial;
   all currently implicit). Ratify all, none, or per-case; applying
   any requires a rebalance plan for the 24/18/12/6 split-level
   strata (compensating edits, owner-approved).
3. **Non-exact reuse rule** — 100 reported rows vs the rejected
   round-2 fixture (0 exact; 6 high-risk rows manually reviewed in
   the iteration-1 report). Standing owner-approved rule needed if
   any class of them is to be excluded from freeze-time review;
   currently report-only. C24~R-cali29 (0.80, same players, tense
   variant) is the strongest row and a reword candidate.
4. **C45 rejected-fixture echo** (0.68, migration-flagged) —
   reported, not fixed; owner may reword or accept. Boundary stays
   null per owner decision.

## Engineering work (offline, no hosted calls)

5. **Runner statistics** (`run_pilot.py`): per-tool `coverage_ci95`
   (Clopper-Pearson); paired effect sizes with CIs on the McNemar
   arm comparisons.
6. **Freeze manifest**: hash `review_missing_context.json` +
   `audit_datasets.py` + `run_pilot.py` + `agents/router.py` +
   `prompts/router_v0.4.j2` into the manifest (the production
   router + orchestrator prompt are pinned because the
   final_answer refactor changed the terminal contract — a freeze
   must attest the router behavior it was validated against);
   freeze-time cache attestation — no held-out query may have a
   cache entry in EITHER root (`cache/` or `cache_exploration/`).
7. **Marginal metadata** (informational): H11's "gagné en impact"
   is a weaker clear-cut signal than the original; consider signal
   strength guidance in tranche-2 authoring rather than rewording.

## Standing constraints (unchanged)

- No freeze, no confirmatory scoring, no held-out/review scoring,
  no hosted calls, no spending, no production routing changes
  without owner approval.
- Pass 2 (exploration track) remains NO-GO until its own items
  1–4 are complete (estimator bake-off done; sealed bundle done;
  authorization artifact + pre-registered plan pending owner
  action).
- Tranche-2 sizing: 540+540, cluster-aware conservative widths;
  450 H0 per route required to certify a 0.05 target (n=50 bound
  is 5.82% even at zero exceedances).
