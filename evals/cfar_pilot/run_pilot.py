# evals/cfar_pilot/run_pilot.py
#
# Offline cfar pilot — calibration, held-out validation, three arms,
# review-set diagnostics.  NOTHING here touches production routing.
#
# Classification-only: this pilot measures TOOL SELECTION.  No argument-
# generation claim is made or implied — expected_args are recorded for
# a later, separately-gated pilot.
#
# Frozen-decision language (adjudication 3c01ea5):
#   · budget: 0.05 per tool — an EXPLORATORY budget approved for
#     exploratory use only.  Not a standard budget.  No system-wide
#     guarantee is claimed from one normalized Choice distribution.
#   · cfar arm: zero or multiple tools above threshold → abstain.
#     Never fall back to argmax or the router inside the arm.
#   · claim scope: conditional single-tool routing.  The review/
#     missing-context set is a persistent diagnostic set (it reuses the
#     dev_hard ambiguous cases by design) — not independent evidence.
#
# Run:  cd evals/cfar_pilot && TYPESAFE_API_KEY=... python -m run_pilot

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cfar
from scipy.stats import beta as _beta

from jev_client import make_route_scorer, score_queries, usage
from tool_options import TOOLS, prompt_hash

_HERE = Path(__file__).parent
_DATASETS = _HERE / "datasets"
_ARTIFACTS = _HERE / "artifacts"

# EXPLORATORY budget (0.05/tool) — approved for exploratory use only.
TARGET_PFA = {t: 0.05 for t in TOOLS}

BOUNDARY_PAIRS = [("analyze", "trend"), ("analyze", "compare"),
                  ("analyze", "similar"), ("similar", "discover"),
                  ("discover", "shortlist")]

SCORER_IDENTITY = {t: {"scorer": "jev", "model": "jev-1.16.0",
                       "adapter": "tool-router-v0.1"}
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
        "adjudication_sha256": _HERE / "ADJUDICATION.md",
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


def _latency_summary(cold_s: float, warm_s: float,
                     router_lats: list[float]) -> dict:
    """Cold / warm / router latency reported SEPARATELY — conflating
    cached and live calls was adjudication blocker 4."""
    return {
        "jev_cold_live_per_query": cold_s,
        "jev_warm_cache_total": warm_s,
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
# Metrics — joint correctness, accepted precision, per-tool coverage   #
# and correctness reported separately (adjudication blocker 5)        #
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
        per_tool[t] = {
            "coverage": len(acc) / len(own) if own else None,
            "correctness": k / len(acc) if acc else None,
            "k": k, "n_accepted": len(acc), "n_own": len(own),
            "ci95": [lo, hi],
        }

    cols = TOOLS + ["other"]
    confusion = {t: {u: 0 for u in cols} for t in TOOLS}
    for i in range(n):
        if not abstain[i] and expected[i] in confusion:
            p = preds[i] if preds[i] in cols else "other"
            confusion[expected[i]][p] += 1

    m = {
        "arm": name,
        "joint_correctness": len(correct) / n,   # correct-accepted / all
        "accepted_precision": (len(correct) / len(accepted)
                               if accepted else None),
        "coverage": len(accepted) / n,
        "abstention_rate": 1 - len(accepted) / n,
        "per_tool": per_tool,
        "confusion_matrix": confusion,
    }
    # top-1 accuracy is only defined for full-coverage arms
    if len(accepted) == n:
        m["top1_accuracy"] = len(correct) / n
    return m


def _boundary_report(expected: list[str], preds: list[str],
                     abstain: list[bool], cases: list[dict]) -> dict:
    """Per-pair errors AND denominators — oversampling one pair cannot
    hide another (adjudication blocker 7)."""
    out = {}
    for a, b in BOUNDARY_PAIRS:
        idx = [i for i, e in enumerate(expected) if e in (a, b)]
        errs = [{"case": cases[i]["case"], "expected": expected[i],
                 "predicted": preds[i]}
                for i in idx if not abstain[i] and preds[i] != expected[i]]
        out[f"{a}<->{b}"] = {
            "n_cases": len(idx),
            "n_accepted": sum(1 for i in idx if not abstain[i]),
            "n_errors": len(errs),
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

    scorers = {t: make_route_scorer(t) for t in TOOLS}
    canonical_prompt = prompt_hash()  # identity marker for cfar calls

    # ---- calibration: prompts + scorer identity recorded ------------- #
    h0, h1 = _split_routes(cal_cases)
    print(f"calibrating {len(TOOLS)} routes (exploratory pfa=0.05)…")
    evidence = cfar.calibrate_from_texts(
        scorers, h0_texts=h0, h1_texts=h1,
        target_pfa=TARGET_PFA,
        prompts={t: f"tool-router-v0.1:{canonical_prompt}" for t in TOOLS},
        scorer_identity=SCORER_IDENTITY,
    )
    manifest = evidence.manifest
    thresholds = {t: manifest.thresholds[t] for t in TOOLS}
    print("thresholds:", {t: round(v, 4) for t, v in thresholds.items()})

    # scorer identity fully verified — strict, every route
    mismatches = manifest.verify_identity(SCORER_IDENTITY, strict=True)
    if mismatches:
        raise SystemExit(f"scorer identity mismatch: {mismatches}")

    # ---- held-out validation: refuses on contamination by default ----- #
    v_h0, v_h1 = _split_routes(held_cases)
    report = cfar.validate_from_texts(
        manifest, scorers, heldout_h0_texts=v_h0, h1_texts=v_h1,
        prompts={t: f"tool-router-v0.1:{canonical_prompt}" for t in TOOLS},
        scorer_identity=SCORER_IDENTITY,
    )
    print("\nheld-out validation (contamination-refusing, identity-"
          "verified):")
    print(json.dumps(report.summary, indent=2, default=str))

    # ---- score held-out via Jev — cache verified shared --------------- #
    expected = [c["expected_tool"] for c in held_cases]
    held_q = [c["case"] for c in held_cases]
    calls_before = usage["calls"]
    t0 = time.perf_counter()
    dists = score_queries(held_q)
    warm_s = time.perf_counter() - t0
    unique_calls = usage["calls"] - calls_before
    print(f"\nshared-cache check: {unique_calls} live call(s) for "
          f"{len(set(held_q))} unique queries "
          f"({'OK' if unique_calls <= len(set(held_q)) else 'LEAK'})")

    # cold live latency on a fresh sample (cache disabled)
    cold_sample = held_q[:5]
    t0 = time.perf_counter()
    score_queries(cold_sample, use_cache=False)
    cold_s = (time.perf_counter() - t0) / len(cold_sample)

    # arm 2 — Jev argmax
    argmax_preds = [max(d, key=d.get) for d in dists]
    m_argmax = _arm_metrics("jev-argmax", expected, argmax_preds)

    # arm 3 — Jev + cfar: exactly one above threshold → select,
    #         zero or multiple → ABSTAIN (no fallback, ever)
    cfar_preds, abstain = [], []
    for d in dists:
        triggered = [t for t in TOOLS if d[t] >= thresholds[t]]
        cfar_preds.append(triggered[0] if len(triggered) == 1 else "abstain")
        abstain.append(len(triggered) != 1)
    m_cfar = _arm_metrics("jev+cfar", expected, cfar_preds, abstain)
    m_cfar["zero_trigger_rate"] = sum(
        1 for d in dists
        if not any(d[t] >= thresholds[t] for t in TOOLS)) / len(dists)
    m_cfar["multi_trigger_rate"] = sum(
        1 for d in dists
        if sum(1 for t in TOOLS if d[t] >= thresholds[t]) > 1) / len(dists)

    # arm 1 — existing router (live)
    print("routing held-out queries through the existing router…")
    router_preds, router_lats = _existing_router_arm(held_q)
    m_router = _arm_metrics("existing-router", expected, router_preds)

    # per-tool false activation (cfar arm, held-out H0)
    fa = {}
    for t in TOOLS:
        h0_idx = [i for i, e in enumerate(expected) if e != t]
        k = sum(1 for i in h0_idx if not abstain[i]
                and cfar_preds[i] == t)
        lo, hi = _clopper_pearson(k, len(h0_idx))
        fa[t] = {"k": k, "n": len(h0_idx), "rate": k / len(h0_idx),
                 "ci95": [lo, hi], "budget": TARGET_PFA[t],
                 "over_budget": k / len(h0_idx) > TARGET_PFA[t]}

    # ---- review / missing-context diagnostics (all three arms) ------- #
    review_out = {}
    review_p = _DATASETS / "review_missing_context.json"
    if review_p.exists():
        review = json.loads(review_p.read_text())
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
            if c["kind"] == "missing_context" and max(d.values()) >= 0.90:
                confident.append({"case": c["case"], "kind": c["kind"],
                                  "arm": "jev-argmax",
                                  "choice": am,
                                  "winner": max(d.values())})
            if (c["kind"] in ("missing_context", "chained")
                    and not ab and max(d.values()) >= 0.90):
                confident.append({"case": c["case"], "kind": c["kind"],
                                  "arm": "jev+cfar", "choice": cf,
                                  "winner": max(d.values())})
        review_out = {
            "note": "persistent diagnostic set — reuses dev_hard "
                    "ambiguous cases by design; NOT independent "
                    "held-out evidence",
            "per_case": [
                {"case": c["case"], "kind": c["kind"],
                 "router_action": ra, "argmax": am,
                 "argmax_winner": max(d.values()), "cfar": cf,
                 "cfar_abstained": ab}
                for c, ra, am, d, cf, ab in zip(
                    review, r_router, r_argmax, r_dists, r_cfar, r_abst)
            ],
            "confident_context_failures": confident,
        }
        print(f"\nreview set: {len(confident)} confident context "
              f"failure(s) (winner ≥ 0.90 on missing-context/chained)")

    # ---- report ------------------------------------------------------ #
    out = {
        "classification": ("classification-only pilot — tool selection; "
                           "no argument-generation claim"),
        "claim_scope": "conditional single-tool routing",
        "frozen": {
            "jev_model": "jev-1.16.0",
            "target_pfa": TARGET_PFA,
            "budget_status": "exploratory budget (0.05/tool), approved "
                             "for exploratory use only — not a standard "
                             "budget, no system-wide guarantee",
            "cfar_arm_policy": "zero/multiple triggers → abstain; no "
                               "fallback to argmax or router",
            "freeze_manifest": freeze,
        },
        "thresholds": thresholds,
        "heldout_validation_summary": report.summary,
        "arms": [m_router, m_argmax, m_cfar],
        "boundary_pairs": {
            "router": _boundary_report(expected, router_preds,
                                       [False] * len(expected), held_cases),
            "argmax": _boundary_report(expected, argmax_preds,
                                       [False] * len(expected), held_cases),
            "cfar": _boundary_report(expected, cfar_preds, abstain,
                                     held_cases),
        },
        "false_activation_heldout": fa,
        "review_missing_context": review_out,
        "latency_s": _latency_summary(cold_s, warm_s, router_lats),
        "usage": dict(usage),
    }
    _ARTIFACTS.mkdir(exist_ok=True)
    (_ARTIFACTS / "pilot_report.json").write_text(
        json.dumps(out, indent=2, default=str))

    print("\n=== ARMS (joint correctness | coverage | accepted precision) ===")
    for m in out["arms"]:
        ap = (f"{m['accepted_precision']:.1%}"
              if m["accepted_precision"] is not None else "n/a")
        print(f"{m['arm']}: {m['joint_correctness']:.1%} | "
              f"{m['coverage']:.1%} | {ap}")
    print("\nfalse activation (held-out H0):")
    for t, v in fa.items():
        print(f"  {t}: {v['rate']:.1%} CI95=[{v['ci95'][0]:.1%}, "
              f"{v['ci95'][1]:.1%}] budget={v['budget']:.0%} "
              f"over_budget={v['over_budget']}")
    print("\nNOTE: over_budget fails the pilot; inconclusive is not a "
          "pass. Comparative statistics (paired CIs, multiplicity "
          "control) are NOT implemented — this is a classification-only "
          "pilot.")
    print("artifact: artifacts/pilot_report.json")


if __name__ == "__main__":
    main()
