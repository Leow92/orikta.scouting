# Round-3.1 owner-review proposal

Date: 2026-12-23  
Status: **proposal only, not freeze-valid**

## Contents

`candidate_dispositions_OWNER_PROPOSAL.json` contains all 36 template IDs with a disposition, decision date, rationale, and required edit where applicable.

- Candidate pairs: 14 acceptable, 4 reworded.
- Rejected-round-2 reuses: 17 reworded, 1 excluded.
- Total: 14 acceptable, 21 reworded, 1 excluded.

H15 is excluded because it is a verbatim rejected calibration case migrated into heldout. C54xH56 is acceptable only for the corrected reason that both are shortlist view cases in deliberately different design cells: near-boundary discover-shortlist versus adversarial compare-shortlist. H56 is not a compare-tool case.

## Process warning: blind strata must be redone

No strata assignments are included. While checking prior reuse evidence, the reviewer opened a historical case-decision file that exposed current stratum labels for some blind cases. The initial strata worksheet was therefore quarantined and must not be used.

A fresh reviewer who has not seen the current labels must complete `strata_readjudication_blind.md`. Do not use this reviewer's earlier assignments as blind evidence.

## Open issues before freeze

1. Apply every proposed reword or exclusion, preserving split, tool, language, stratum, boundary, and cluster. If a replacement no longer supports its metadata, stop for owner review rather than silently relabeling it.
2. Rerun automatic blockers, candidate pairs, rejected-reuse detection, balance checks, mirroring, negative controls, and network-blocked tests.
3. Resolve C45 using its case notes, which were not supplied.
4. Expand the disposition process to non-exact rejected-reuse rows outside the 36-ID template, or record an owner-approved rule explaining why they are non-blocking. Examples in the supplied audit include C50~R-held45 (seq 0.9114, migration true), C58~R-held58 (0.8966, migration true), H42~R-held33 (0.8791), and C43~R-held42 (0.8718, migration true).
5. Only after those steps may the agent transpose the decisions into the final `candidate_dispositions.json`, recompute the snapshot, and request freeze approval.

Do not rename the proposal to the final gate file merely to satisfy `freeze_splits.py`.
