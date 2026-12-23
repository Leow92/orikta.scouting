# PASS 2 ANALYSIS PLAN — pre-registered

**Status: PRE-REGISTERED (2026-12-23) before any pass-2 scoring.**
This file is hashed into every pass-2 input snapshot
(`_snapshot_hashes`), so the rules below cannot be edited after a
pass starts without invalidating its snapshot. Pass 2 itself remains
NO-GO until the owner's items 1–4 are complete (estimator bake-off,
sealed pass-1 bundle, authorization artifact, this plan).

## 1. Data

Same 198-query allowlist as pass 1 (calibration 60 + dev 60 +
dev_hard hard-rows 78; the 12 review rows stay excluded). Held-out
and review queries are never scored (mechanical guard unchanged).
**Dev and dev_hard remain tuning data** — their numbers are
diagnostics, never generalization estimates.

## 2. Estimator arms

- **Arm A — EVT (cfar 0.5.1, `evt_montecarlo`)**: primary. Used
  per route and per target PFA exactly as in pass 1.
- **Arm B — nonparametric fallback (`nonparam-v1`)**: used when EVT
  is infeasible (constant H0, tail-extraction failure). It reports
  the zero-exceedance threshold, observed PFA, the Clopper-Pearson
  95% upper bound, and H1 recall. **It never manufactures a precise
  0.05 threshold**: when the finite-sample bound exceeds the
  target (always true at n=50 H0), the route is reported as
  `certifies_target: false` with the bound stated.

Owner framing (2026-12-23), binding on interpretation: constant-zero
H0 is not itself an estimator bug — with H1 well above zero the
observed classes are perfectly separated; EVT simply cannot extract
a tail from a point mass. Estimator degeneracy and separation are
reported separately, never conflated.

## 3. Threshold selection rule

Per route and target PFA (0.02 / 0.05 PROPOSED / 0.10):

1. If EVT is calibratable: report the EVT threshold, CI95,
   reference PFA, and `over_target` (reference PFA > target).
   `over_target: true` means the budget was NOT met — calibratable
   does not mean certified.
2. Else: report the nonparam-v1 result with its finite-sample
   bound; `certifies_target` is false whenever the bound exceeds
   the target.
3. Both arms are always reported side by side (bake-off artifact:
   `artifacts/exploration/estimator_bakeoff.json`). No single
   threshold is selected for production use in this track —
   selection is a confirmatory-track decision.

## 4. Abstention

cfar arm policy unchanged: exactly one tool above threshold →
select; zero or multiple → abstain. No fallback routing, ever.
Risk-coverage curves (by winner and by margin) are reported per
split at coverages 0.5–1.0. Abstention removing the observed errors
remains a HYPOTHESIS; n=2 errors cannot establish it.

## 5. Per-route intervals

- EVT: bootstrap CI95 as reported by cfar.
- nonparam-v1: Clopper-Pearson 95% bounds on the observed
  exceedance count.
- Cluster-aware intervals are deferred to tranche-2 (clusters exist
  there); tranche-2 sizing uses the widest observed interval width,
  never the best-looking pass.

## 6. Prompt-comparison rules

- Prompt versions are compared **only within the same snapshot**
  (protocol §3). Pass 2 runs under prompt v0.2
  (`98ee28387a8983e5`) with a NEW snapshot generation (runner code
  changed since pass 1), so **pass 2 vs pass 1 differences are
  descriptive only and confounded** (prompt + code changed
  together). No causal prompt attribution is claimed from a
  cross-snapshot pair.
- Thresholds are never mixed across prompt versions; each pass's
  thresholds stand alone.
- The pass-1 record (prompt `fa85a77704456dee`, snapshot
  `98370dfb1387fc37`) is sealed: `artifacts/exploration/
  sealed_pass1/`.

## 7. Statistical catch (owner, 2026-12-23) — binding

With n=50 H0 cases, even ZERO observed false activations gives a
Clopper-Pearson 95% upper bound of 1 − 0.05^(1/50) ≈ **5.82%** —
a 0.05 false-activation rate is NOT certifiable at 95% confidence
on tranche-1 calibration, regardless of estimator. The minimum n
that certifies 0.05 at zero exceedances is 59. This strengthens the
case for the planned **450 H0 cases per route** in tranche-2 (bound
≈ 0.67% at zero exceedances, with headroom for nonzero counts),
with cluster-aware sizing — rather than for softer prompts.

## 8. Pass-2 authorization (mechanical gate)

Pass 2 requires `artifacts/exploration/pass_authorization.json`
(owner-created), bound to: the CURRENT prompt sha, the CURRENT
snapshot sha (`python -m run_exploration --snapshot-only` prints
both), `cap_attempts`, `retry_allowance`, `pricing`
(usd_per_1k_input_tokens, usd_per_1k_output_tokens), and
`usd_ceiling`. The runner refuses any pass 2+ attempt without a
valid artifact; the USD ceiling is enforced pre-attempt. **No
artifact, no calls.**

## 9. Success questions (exploratory, pass 2)

1. Does v0.2 + nonparam-v1 produce reportable per-route thresholds
   with honest finite-sample bounds?
2. Do the two pass-1 dev_hard errors (Doué trend→analyze; Yamal
   similar→analyze) move under the disambiguated prompt?
3. Does the saturation profile (180/198 winners ≥ 0.98) change?
4. Do near-boundary negatives elicit nonzero H0 scores under v0.2?

Nothing here authorizes hosted calls; this plan is a precondition,
not a trigger.
