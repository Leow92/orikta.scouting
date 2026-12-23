# evals/cfar_pilot/run_pilot.py
#
# Offline cfar pilot — calibration, held-out validation, three arms,
# review-set diagnostics.  NOTHING here touches production routing.
#
# Classification-only: this pilot measures TOOL SELECTION.  No argument-
# generation claim is made or implied — expected_args are recorded for
# a later, separately-gated pilot.
#
# Round-2 (fc39a3c4) adjudication blockers implemented here:
#   1. boundary report keyed on case boundary METADATA with explicit
#      denominators; pair confusions (a→b / b→a) reported separately
#      from other wrong predictions;
#   2. Clopper-Pearson CIs on joint correctness and coverage, overall
#      and per tool (joint = correct AND accepted, k/n_own);
#   3. hard-stop cache accounting: live calls are predicted from a
#      start-of-run cache snapshot; any mismatch stops the pilot;
#   4. seeded randomization (cold sample, arm evaluation order) and
#      per-query warm latency percentiles for Jev;
#   5. exact McNemar on the three pairwise arm comparisons with
#      Holm-Bonferroni correction, plus cluster bootstrap CIs — cases
#      cluster, so the effective sample size is the cluster count;
#   6. budget language: 0.05/tool is a PROPOSAL pending owner approval
#      — over_budget flags are adjudication input, not an automatic
#      pilot failure;
#   7. cfar receives the full canonical prompt CONTENT (sorted JSON),
#      not a hash marker; the file hash is recorded separately;
#   8. held-out validation postconditions are hard requirements:
#      contaminated is False, identity checked, no unverified routes.
#
# Frozen-decision language (adjudications 3c01ea5 / fc39a3c4):
#   · cfar arm: zero or multiple tools above threshold → abstain.
#     Never fall back to argmax or the router inside the arm.
#   · claim scope: conditional single-tool routing.  The review/
#     missing-context set is a persistent diagnostic set (it reuses the
#     dev_hard ambiguous cases by design) — not independent evidence.
#
# Run:  cd evals/cfar_pilot && TYPESAFE_API_KEY=... python -m run_pilot

from __future__ import annotations

import hashlib
import itertools
import json
import random
import time
from pathlib import Path

import cfar
from scipy.stats import beta as _beta
from scipy.stats import binom as _binom

from jev_client import (_cache_path, make_route_scorer, score_queries,
                        usage)
from tool_options import (ADAPTER_VERSION, TOOLS, canonical_prompt_content,
                          prompt_hash)

_HERE = Path(__file__).parent
_DATASETS = _HERE / "datasets"
_ARTIFACTS = _HERE / "artifacts"

# PROPOSED exploratory budget (0.05/tool) — a PROPOSAL pending owner
# approval.  NOT an approved budget; no system-wide guarantee is claimed
# from one normalized Choice distribution.
TARGET_PFA = {t: 0.05 for t in TOOLS}

SEED = 20241222          # same seed family as the audit's null model

BOUNDARY_PAIRS = [("analyze", "trend"), ("analyze", "compare"),
                  ("analyze", "similar"), ("similar", "discover"),
                  ("discover", "shortlist"),
                  # round-3.1: real confusions of H56/H57/H58 were
                  # labeled with the wrong tracked pair — track them
                  # instead of hiding real boundary structure
                  ("compare", "trend"), ("compare", "shortlist")]

SCORER_IDENTITY = {t: {"scorer": "jev", "model": "jev-1.16.0",
                       "adapter": ADAPTER_VERSION}
                   for t in TOOLS}


# ------------------------------------------------------------------ #
# Freeze verification — every frozen artifact, not just datasets       #
# ------------------------------------------------------------------ #
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _verify_freeze() -> dict:
    manifest_p = _ARTIFACTS / "freeze_manifest.json"
    if not manifest_p.exists():
        raise SystemExit("no freeze manifest — adjudicate, then run "
                         "freeze_splits.py before scoring")
    m = json.loads(manifest_p.read_text())

    checks = {
        "calibration_sha256": _DATASETS / "calibration.json",
        "heldout_sha256": _DATASETS / "heldout.json",
        "labeling_guide_sha256": _HERE / "LABELING_GUIDE.md",
        "dataset_protocol_sha256": _HERE / "DATASET_PROTOCOL.md",
        "analysis_plan_sha256": _HERE / "ANALYSIS_PLAN.md",
        "adjudication_sha256": _HERE / "ADJUDICATION.md",
        # round-3.1 backlog item 6: the review set and the audit +
        # runner CODE are frozen too — a post-freeze edit to any of
        # them invalidates the manifest
        "review_set_sha256": _DATASETS / "review_missing_context.json",
        "audit_code_sha256": _HERE / "audit_datasets.py",
        "runner_code_sha256": _HERE / "run_pilot.py",
        "owner_approval_sha256": _ARTIFACTS / "owner_approval.json",
    }
    for key, path in checks.items():
        if key not in m:
            raise SystemExit(f"freeze manifest missing {key}")
        if not path.exists():
            raise SystemExit(f"frozen artifact missing: {path}")
        if _sha(path)[:16] != m[key]:
            raise SystemExit(f"freeze violated: {path.name} changed "
                             "after freeze")
    if prompt_hash() != m["scorer_prompt_sha256"]:
        raise SystemExit("freeze violated: scorer prompt changed")
    if m.get("jev_model") != "jev-1.16.0":
        raise SystemExit("freeze violated: model pin changed")
    if m.get("target_pfa") != TARGET_PFA:
        raise SystemExit("freeze violated: budgets changed")
    return m


# ------------------------------------------------------------------ #
# Dataset loading                                                      #
# ------------------------------------------------------------------ #
def _load(name: str) -> list[dict]:
    p = _DATASETS / name
    if not p.exists():
        raise SystemExit(f"{name} not found — author and adjudicate it "
                         "first (see DATASET_PROTOCOL.md)")
    return json.loads(p.read_text())


def _split_routes(cases: list[dict]):
    h1: dict[str, list[str]] = {t: [] for t in TOOLS}
    h0: dict[str, list[str]] = {t: [] for t in TOOLS}
    for c in cases:
        for t in TOOLS:
            (h1 if c["expected_tool"] == t else h0)[t].append(c["case"])
    return h0, h1


# ------------------------------------------------------------------ #
# Statistics                                                           #
# ------------------------------------------------------------------ #
def _clopper_pearson(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else _beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else _beta.ppf(1 - a / 2, k + 1, n - k)
    return (lo, hi)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))]


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar on the discordant-pair counts
    (b = arm-1-only correct, c = arm-2-only correct)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * _binom.cdf(min(b, c), n, 0.5))


def _holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values — order-preserving, monotone."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def _paired_cluster_bootstrap(clusters: list[str],
                              outcomes_a: list[bool],
                              outcomes_b: list[bool],
                              n_boot: int = 2000,
                              seed: int = SEED) -> dict:
    """Cluster bootstrap of the PAIRED accuracy difference between
    two arms (round-3.1 backlog item 5: paired effect sizes with
    CIs).  Clusters are resampled once per replicate and BOTH arms
    are evaluated inside the same resample, preserving the pairing;
    the CI is the percentile interval of the differences."""
    by_cluster: dict[str, tuple[list[bool], list[bool]]] = {}
    for cl, a, b in zip(clusters, outcomes_a, outcomes_b):
        by_cluster.setdefault(cl, ([], []))
        by_cluster[cl][0].append(bool(a))
        by_cluster[cl][1].append(bool(b))
    names = sorted(by_cluster)
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        picked = [rng.choice(names) for _ in names]
        va = [ok for cl in picked for ok in by_cluster[cl][0]]
        vb = [ok for cl in picked for ok in by_cluster[cl][1]]
        diffs.append(sum(va) / len(va) - sum(vb) / len(vb))
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    return {"n_clusters": len(names), "ci95": [lo, hi]}


def _cluster_bootstrap(clusters: list[str], outcomes: list[bool],
                       n_boot: int = 2000, seed: int = SEED) -> dict:
    """Resample CLUSTERS with replacement — cases inside a cluster
    stay together.  The within-split clusters make the i.i.d. per-case
    assumption false (round-2 decision), so the effective sample size
    is the cluster count and the CI comes from the cluster bootstrap."""
    by_cluster: dict[str, list[bool]] = {}
    for cl, ok in zip(clusters, outcomes):
        by_cluster.setdefault(cl, []).append(bool(ok))
    names = sorted(by_cluster)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        picked = [rng.choice(names) for _ in names]
        vals = [ok for cl in picked for ok in by_cluster[cl]]
        means.append(sum(vals) / len(vals))
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[min(len(means) - 1, int(0.975 * len(means)))]
    return {"n_clusters": len(names),
            "effective_sample_size": len(names),
            "ci95": [lo, hi]}


def _cache_misses(queries: list[str]) -> int:
    """Unique queries with no cached distribution — the predicted
    number of live calls (blocker 3)."""
    return sum(1 for q in dict.fromkeys(queries)
               if not _cache_path(q).exists())


def _check_validation_postconditions(report) -> None:
    """Blocker 8: validation must positively verify non-contamination,
    scorer identity, and every route — anything else stops the pilot."""
    if report.contaminated is not False:
        raise SystemExit("held-out validation did not verify "
                         "non-contamination "
                         f"(contaminated={report.contaminated!r})")
    if not report.identity_checked:
        raise SystemExit("held-out validation did not verify scorer "
                         "identity")
    if report.unverified_routes:
        raise SystemExit(f"unverified routes: {report.unverified_routes}")


def _latency_summary(cold_s: float, warm_lats: list[float],
                     router_lats: list[float]) -> dict:
    """Cold / warm / router latency reported SEPARATELY with Jev
    per-query warm percentiles — conflating cached and live calls was
    adjudication blocker 4."""
    return {
        "jev_cold_live_per_query": cold_s,
        "jev_warm_cache_total": sum(warm_lats),
        "jev_warm_per_query_p50": _pct(warm_lats, 0.50),
        "jev_warm_per_query_p95": _pct(warm_lats, 0.95),
        "jev_warm_per_query_p99": _pct(warm_lats, 0.99),
        "router_p50": _pct(router_lats, 0.50),
        "router_p95": _pct(router_lats, 0.95),
        "router_p99": _pct(router_lats, 0.99),
    }


# ------------------------------------------------------------------ #
# Arms                                                                 #
# ------------------------------------------------------------------ #
def _existing_router_arm(queries: list[str]) -> tuple[list[str], list[float]]:
    """First routing decision of the production router, per query."""
    import agents.router as router

    preds, lats = [], []
    for q in queries:
        t0 = time.perf_counter()
        messages = [{"role": "system", "content": router._ROUTER_SYSTEM},
                    {"role": "user", "content": q}]
        routing = router._llm_turn(messages)
        lats.append(time.perf_counter() - t0)
        preds.append((routing or {}).get("action") or "unknown")
    return preds, lats


# ------------------------------------------------------------------ #
# Metrics — joint correctness, accepted precision, coverage, each with
# Clopper-Pearson CIs; per-tool coverage/correctness/joint reported
# separately (adjudication blockers 2 and 5)                          #
# ------------------------------------------------------------------ #
def _arm_metrics(name: str, expected: list[str], preds: list[str],
                 abstain: list[bool] | None = None) -> dict:
    n = len(expected)
    abstain = abstain or [False] * n
    accepted = [i for i in range(n) if not abstain[i]]
    correct = [i for i in accepted if preds[i] == expected[i]]

    per_tool = {}
    for t in TOOLS:
        own = [i for i in range(n) if expected[i] == t]
        acc = [i for i in own if not abstain[i]]
        k = sum(1 for i in acc if preds[i] == t)
        lo, hi = _clopper_pearson(k, len(acc)) if acc else (0.0, 1.0)
        joint_k = sum(1 for i in own
                      if not abstain[i] and preds[i] == t)
        jlo, jhi = (_clopper_pearson(joint_k, len(own))
                    if own else (0.0, 1.0))
        cov_lo, cov_hi = (_clopper_pearson(len(acc), len(own))
                          if own else (0.0, 1.0))
        per_tool[t] = {
            "coverage": len(acc) / len(own) if own else None,
            # round-3.1: per-tool coverage CI (owner backlog item 5)
            "coverage_ci95": [cov_lo, cov_hi],
            "correctness": k / len(acc) if acc else None,
            "k": k, "n_accepted": len(acc), "n_own": len(own),
            "ci95": [lo, hi],
            "joint_k": joint_k,
            "joint_correctness": (joint_k / len(own)
                                 if own else None),
            "joint_ci95": [jlo, jhi],
        }

    cols = TOOLS + ["other"]
    confusion = {t: {u: 0 for u in cols} for t in TOOLS}
    for i in range(n):
        if not abstain[i] and expected[i] in confusion:
            p = preds[i] if preds[i] in cols else "other"
            confusion[expected[i]][p] += 1

    jlo, jhi = _clopper_pearson(len(correct), n)
    clo, chi = _clopper_pearson(len(accepted), n)
    m = {
        "arm": name,
        "joint_correctness": len(correct) / n,   # correct-accepted / all
        "joint_correctness_ci95": [jlo, jhi],
        "accepted_precision": (len(correct) / len(accepted)
                               if accepted else None),
        "coverage": len(accepted) / n,
        "coverage_ci95": [clo, chi],
        "abstention_rate": 1 - len(accepted) / n,
        "per_tool": per_tool,
        "confusion_matrix": confusion,
    }
    if accepted:
        plo, phi = _clopper_pearson(len(correct), len(accepted))
        m["accepted_precision_ci95"] = [plo, phi]
    # top-1 accuracy is only defined for full-coverage arms
    if len(accepted) == n:
        m["top1_accuracy"] = len(correct) / n
    return m


def _boundary_report(cases: list[dict], preds: list[str],
                     abstain: list[bool]) -> dict:
    """Per-pair denominators from case boundary METADATA (round-2
    blocker 1: expected-tool membership let oversampled pairs hide).
    Pair confusions (expected a → predicted b, or b → a) are reported
    separately from other wrong predictions."""
    out = {}
    for a, b in BOUNDARY_PAIRS:
        idx = [i for i, c in enumerate(cases)
               if c.get("boundary") in (f"{a}-{b}", f"{b}-{a}")]
        pair_conf = other_wrong = 0
        errs = []
        for i in idx:
            if abstain[i] or preds[i] == cases[i]["expected_tool"]:
                continue
            if preds[i] in (a, b):
                cls, pair_conf = "pair-confusion", pair_conf + 1
            else:
                cls, other_wrong = "other-wrong", other_wrong + 1
            errs.append({"case": cases[i]["case"],
                         "expected": cases[i]["expected_tool"],
                         "predicted": preds[i],
                         "error_class": cls})
        out[f"{a}<->{b}"] = {
            "n_cases": len(idx),
            "n_accepted": sum(1 for i in idx if not abstain[i]),
            "n_pair_confusions": pair_conf,
            "n_other_wrong": other_wrong,
            "errors": errs,
        }
    return out


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #
def main() -> None:
    freeze = _verify_freeze()
    cal_cases = _load("calibration.json")
    held_cases = _load("heldout.json")
    review_p = _DATASETS / "review_missing_context.json"
    review = json.loads(review_p.read_text()) if review_p.exists() else []

    # ---- blocker 3: predict live calls from a start-of-run snapshot -- #
    all_queries = ([c["case"] for c in cal_cases]
                   + [c["case"] for c in held_cases]
                   + [c["case"] for c in review])
    expected_new = _cache_misses(all_queries)
    calls0 = usage["calls"]

    # ---- blocker 4: seeded randomization ----------------------------- #
    rng = random.Random(SEED)
    held_q = [c["case"] for c in held_cases]
    cold_sample = rng.sample(held_q, min(5, len(held_q)))
    arm_order = rng.sample(
        ["existing-router", "jev-argmax", "jev+cfar"], 3)

    scorers = {t: make_route_scorer(t) for t in TOOLS}

    # ---- calibration: full canonical prompt content (blocker 7) ------ #
    h0, h1 = _split_routes(cal_cases)
    print(f"calibrating {len(TOOLS)} routes (proposed pfa=0.05)…")
    evidence = cfar.calibrate_from_texts(
        scorers, h0_texts=h0, h1_texts=h1,
        target_pfa=TARGET_PFA,
        prompts={t: canonical_prompt_content() for t in TOOLS},
        scorer_identity=SCORER_IDENTITY,
    )
    manifest = evidence.manifest
    thresholds = {t: manifest.routes[t].threshold for t in TOOLS}
    print("thresholds:", {t: round(v, 4) for t, v in thresholds.items()})

    # scorer identity fully verified — strict, every route
    mismatches = manifest.verify_identity(SCORER_IDENTITY, strict=True)
    if mismatches:
        raise SystemExit(f"scorer identity mismatch: {mismatches}")

    # ---- held-out validation + blocker 8 postconditions -------------- #
    v_h0, v_h1 = _split_routes(held_cases)
    report = cfar.validate_from_texts(
        manifest, scorers, heldout_h0_texts=v_h0, h1_texts=v_h1,
        prompts={t: canonical_prompt_content() for t in TOOLS},
        scorer_identity=SCORER_IDENTITY,
    )
    _check_validation_postconditions(report)
    print("\nheld-out validation (contamination-refusing, identity-"
          "verified):")
    print(json.dumps(report.summary, indent=2, default=str))

    # ---- arms, evaluated in seeded order (blocker 4) ----------------- #
    expected = [c["expected_tool"] for c in held_cases]
    dists: list[dict[str, float]] | None = None
    router_preds: list[str] | None = None
    router_lats: list[float] | None = None
    argmax_preds: list[str] | None = None
    cfar_preds: list[str] | None = None
    abstain: list[bool] | None = None
    for arm in arm_order:
        if arm == "existing-router":
            print("routing held-out queries through the existing router…")
            router_preds, router_lats = _existing_router_arm(held_q)
        else:
            if dists is None:
                dists = score_queries(held_q)
            if arm == "jev-argmax":
                argmax_preds = [max(d, key=d.get) for d in dists]
            else:   # jev+cfar: exactly one above threshold → select,
                    # zero or multiple → ABSTAIN (no fallback, ever)
                cfar_preds, abstain = [], []
                for d in dists:
                    triggered = [t for t in TOOLS
                                 if d[t] >= thresholds[t]]
                    cfar_preds.append(
                        triggered[0] if len(triggered) == 1 else "abstain")
                    abstain.append(len(triggered) != 1)

    # per-query warm latency (blocker 4: Jev percentiles, not a total)
    warm_lats: list[float] = []
    for q in held_q:
        t0 = time.perf_counter()
        score_queries([q])
        warm_lats.append(time.perf_counter() - t0)

    # cold live latency on the seeded sample (cache bypassed)
    t0 = time.perf_counter()
    score_queries(cold_sample, use_cache=False)
    cold_s = (time.perf_counter() - t0) / len(cold_sample)

    arm_inputs = {
        "existing-router": (router_preds, [False] * len(expected)),
        "jev-argmax": (argmax_preds, [False] * len(expected)),
        "jev+cfar": (cfar_preds, abstain),
    }
    clusters = [c["cluster"] for c in held_cases]
    arms = []
    for arm in arm_order:
        preds, ab = arm_inputs[arm]
        m = _arm_metrics(arm, expected, preds, ab)
        ok = [not a and p == e
              for p, a, e in zip(preds, ab, expected)]
        m["cluster_bootstrap"] = _cluster_bootstrap(clusters, ok)
        m["effective_sample_size"] = \
            m["cluster_bootstrap"]["effective_sample_size"]
        if arm == "jev+cfar":
            m["zero_trigger_rate"] = sum(
                1 for d in dists
                if not any(d[t] >= thresholds[t] for t in TOOLS)) / len(dists)
            m["multi_trigger_rate"] = sum(
                1 for d in dists
                if sum(1 for t in TOOLS
                       if d[t] >= thresholds[t]) > 1) / len(dists)
        arms.append(m)

    # ---- blocker 5: exact McNemar + Holm on the 3 pairwise arms ------ #
    flags = {arm: [not a and p == e for p, a, e
                   in zip(arm_inputs[arm][0], arm_inputs[arm][1],
                          expected)]
             for arm in arm_order}
    comparisons = []
    for n1, n2 in itertools.combinations(arm_order, 2):
        b = sum(1 for x, y in zip(flags[n1], flags[n2]) if x and not y)
        c = sum(1 for x, y in zip(flags[n1], flags[n2]) if not x and y)
        # round-3.1: paired effect size (accuracy risk difference)
        # with a cluster-bootstrap CI — same resample carries both
        # arms, preserving the pairing
        rd = (sum(flags[n1]) - sum(flags[n2])) / len(expected)
        boot = _paired_cluster_bootstrap(clusters, flags[n1],
                                         flags[n2])
        comparisons.append({"comparison": f"{n1} vs {n2}",
                            "discordant_1_only": b,
                            "discordant_2_only": c,
                            "discordant_total": b + c,
                            "risk_difference": rd,
                            "risk_difference_ci95": boot["ci95"],
                            "p_mcnemar_exact": _mcnemar_exact(b, c)})
    for cmp, p in zip(comparisons,
                      _holm([c["p_mcnemar_exact"] for c in comparisons])):
        cmp["p_holm"] = p

    # per-tool false activation (cfar arm, held-out H0)
    fa = {}
    for t in TOOLS:
        h0_idx = [i for i, e in enumerate(expected) if e != t]
        k = sum(1 for i in h0_idx if not abstain[i]
                and cfar_preds[i] == t)
        lo, hi = _clopper_pearson(k, len(h0_idx))
        fa[t] = {"k": k, "n": len(h0_idx), "rate": k / len(h0_idx),
                 "ci95": [lo, hi], "budget": TARGET_PFA[t],
                 "budget_status": "proposed",
                 "over_budget": k / len(h0_idx) > TARGET_PFA[t]}

    # ---- review / missing-context diagnostics (all three arms) ------- #
    review_out = {}
    if review:
        r_q = [c["case"] for c in review]
        r_dists = score_queries(r_q)
        r_argmax = [max(d, key=d.get) for d in r_dists]
        r_router, _ = _existing_router_arm(r_q)
        r_cfar, r_abst = [], []
        for d in r_dists:
            trig = [t for t in TOOLS if d[t] >= thresholds[t]]
            r_cfar.append(trig[0] if len(trig) == 1 else "abstain")
            r_abst.append(len(trig) != 1)
        confident = []
        for c, am, d, cf, ab in zip(review, r_argmax, r_dists,
                                    r_cfar, r_abst):
            winner = max(d.values())
            if c["flags"]["missing_context"] and winner >= 0.90:
                confident.append({"case": c["case"], "flags": c["flags"],
                                  "arm": "jev-argmax", "choice": am,
                                  "winner": winner})
            if ((c["flags"]["missing_context"] or c["flags"]["chained"])
                    and not ab and winner >= 0.90):
                confident.append({"case": c["case"], "flags": c["flags"],
                                  "arm": "jev+cfar", "choice": cf,
                                  "winner": winner})
        review_out = {
            "note": "persistent diagnostic set — reuses dev_hard "
                    "ambiguous cases by design; NOT independent "
                    "held-out evidence",
            "per_case": [
                {"case": c["case"], "flags": c["flags"],
                 "router_action": ra, "argmax": am,
                 "argmax_winner": max(d.values()), "cfar": cf,
                 "cfar_abstained": ab}
                for c, ra, am, d, cf, ab in zip(
                    review, r_router, r_argmax, r_dists, r_cfar, r_abst)
            ],
            "confident_context_failures": confident,
        }
        print(f"\nreview set: {len(confident)} confident context "
              f"failure(s) (winner ≥ 0.90 on missing-context/chained "
              f"flags)")

    # ---- blocker 3: hard-stop cache accounting ----------------------- #
    calls_delta = usage["calls"] - calls0
    expected_live = expected_new + len(cold_sample)
    accounting = {
        "unique_queries": len(set(all_queries)),
        "expected_new": expected_new,
        "cold_rescored": len(cold_sample),
        "expected_live_calls": expected_live,
        "observed_live_calls": calls_delta,
    }
    if calls_delta != expected_live:
        raise SystemExit(
            f"cache accounting violated: {calls_delta} live call(s), "
            f"expected exactly {expected_live} "
            f"({expected_new} new + {len(cold_sample)} cold) — a retry "
            "or unexpected call trips this check; rerun the pilot")
    accounting["verified"] = True
    print(f"\ncache accounting verified: {calls_delta} live call(s) = "
          f"{expected_new} new + {len(cold_sample)} cold")

    # ---- report ------------------------------------------------------ #
    out = {
        "classification": ("classification-only pilot — tool selection; "
                           "no argument-generation claim"),
        "claim_scope": "conditional single-tool routing",
        "frozen": {
            "jev_model": "jev-1.16.0",
            "scorer_prompt_sha256": prompt_hash(),
            "target_pfa": TARGET_PFA,
            "budget_status": "PROPOSED exploratory budget (0.05/tool) "
                             "— pending owner approval; not a standard "
                             "budget, no system-wide guarantee",
            "cfar_arm_policy": "zero/multiple triggers → abstain; no "
                               "fallback to argmax or router",
            "freeze_manifest": freeze,
        },
        "randomization": {
            "seed": SEED,
            "cold_sample": cold_sample,
            "arm_evaluation_order": arm_order,
        },
        "thresholds": thresholds,
        "heldout_validation_summary": report.summary,
        "arms": arms,
        "pairwise_mcnemar_holm": comparisons,
        "boundary_pairs": {
            arm: _boundary_report(held_cases, arm_inputs[arm][0],
                                 arm_inputs[arm][1])
            for arm in arm_order
        },
        "false_activation_heldout": fa,
        "review_missing_context": review_out,
        "latency_s": _latency_summary(cold_s, warm_lats,
                                       router_lats or []),
        "cache_accounting": accounting,
        "usage": dict(usage),
    }
    _ARTIFACTS.mkdir(exist_ok=True)
    (_ARTIFACTS / "pilot_report.json").write_text(
        json.dumps(out, indent=2, default=str))

    print("\n=== ARMS (joint correctness | coverage | accepted precision) ===")
    for m in out["arms"]:
        ap = (f"{m['accepted_precision']:.1%}"
              if m["accepted_precision"] is not None else "n/a")
        cb = m["cluster_bootstrap"]["ci95"]
        print(f"{m['arm']}: {m['joint_correctness']:.1%} | "
              f"{m['coverage']:.1%} | {ap}  "
              f"cluster-CI95=[{cb[0]:.1%}, {cb[1]:.1%}] "
              f"(effective n={m['effective_sample_size']} clusters)")
    print("\npairwise exact McNemar (Holm-corrected, 3 comparisons):")
    for cmp in comparisons:
        print(f"  {cmp['comparison']}: b={cmp['discordant_1_only']} "
              f"c={cmp['discordant_2_only']} "
              f"p={cmp['p_mcnemar_exact']:.4f} "
              f"p_holm={cmp['p_holm']:.4f}")
    print("\nfalse activation (held-out H0):")
    for t, v in fa.items():
        print(f"  {t}: {v['rate']:.1%} CI95=[{v['ci95'][0]:.1%}, "
              f"{v['ci95'][1]:.1%}] budget={v['budget']:.0%} "
              f"(PROPOSED) over_budget={v['over_budget']}")
    print("\nNOTE: the 0.05/tool budget is a PROPOSAL pending owner "
          "approval — over_budget flags go to the owner; the pilot "
          "does not self-fail on them. Comparative statistics: exact "
          "McNemar with Holm correction; cluster bootstrap CIs.")
    print("artifact: artifacts/pilot_report.json")


if __name__ == "__main__":
    main()
