# evals/cfar_pilot/run_pilot.py
#
# Offline cfar pilot — calibration, held-out validation, and the three
# runtime arms.  NOTHING here touches production routing.
#
# Prerequisites (enforced):
#   · datasets/calibration.json and datasets/heldout.json exist and were
#     adjudicated AFTER the dev-set gate (see run_dev.py)
#   · TYPESAFE_API_KEY is set
#
# Frozen decisions (do not change without a fresh held-out split):
#   · per-tool false-activation budget: 0.05 (exploratory pilot only —
#     NOT a standard budget, NOT a system-wide guarantee)
#   · JEV_MODEL pinned in tool_options.py; a mismatch is a hard error
#   · cfar arm: zero or multiple tools above threshold → abstain.
#     Never fall back to argmax or to the existing router inside the arm.
#
# Run:  cd evals/cfar_pilot && TYPESAFE_API_KEY=... python -m run_pilot

from __future__ import annotations

import json
import time
from pathlib import Path

import cfar
from scipy.stats import beta as _beta

from jev_client import make_route_scorer, score_queries
from tool_options import TOOLS

_HERE = Path(__file__).parent
_DATASETS = _HERE / "datasets"
_ARTIFACTS = _HERE / "artifacts"

TARGET_PFA = {t: 0.05 for t in TOOLS}     # user-approved, exploratory

BOUNDARY_PAIRS = [("analyze", "trend"), ("analyze", "compare"),
                  ("analyze", "similar"), ("similar", "discover"),
                  ("discover", "shortlist")]


def _verify_freeze() -> dict:
    """Refuse to score unless the freeze manifest exists and every hash
    matches — no freeze, no scoring, ever."""
    import hashlib
    manifest_p = _ARTIFACTS / "freeze_manifest.json"
    if not manifest_p.exists():
        raise SystemExit(
            "no freeze manifest — adjudicate the datasets and run "
            "freeze_splits.py before scoring")
    m = json.loads(manifest_p.read_text())
    for name, p in (("calibration_sha256", _DATASETS / "calibration.json"),
                    ("heldout_sha256", _DATASETS / "heldout.json")):
        if hashlib.sha256(p.read_bytes()).hexdigest() != m[name]:
            raise SystemExit(f"freeze violated: {p.name} changed after freeze")
    from tool_options import prompt_hash
    if prompt_hash() != m["scorer_prompt_sha256"]:
        raise SystemExit("freeze violated: scorer prompt changed after freeze")
    return m


# ------------------------------------------------------------------ #
# Dataset loading — one-vs-rest layout                                #
# ------------------------------------------------------------------ #
def _load(name: str) -> list[dict]:
    p = _DATASETS / name
    if not p.exists():
        raise SystemExit(
            f"{name} not found — author and adjudicate it AFTER the dev-set "
            "gate (run_dev.py). It must stay disjoint from dev.json."
        )
    return json.loads(p.read_text())


def _split_routes(cases: list[dict]):
    """One-vs-rest: per tool, H1 = its cases, H0 = everyone else's."""
    h1: dict[str, list[str]] = {t: [] for t in TOOLS}
    h0: dict[str, list[str]] = {t: [] for t in TOOLS}
    for c in cases:
        for t in TOOLS:
            (h1 if c["expected_tool"] == t else h0)[t].append(c["case"])
    return h0, h1


def _clopper_pearson(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    """Exact binomial CI — no large-sample approximation."""
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else _beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else _beta.ppf(1 - a / 2, k + 1, n - k)
    return (lo, hi)


# ------------------------------------------------------------------ #
# Arm 1 — existing router (first action only, offline)                #
# ------------------------------------------------------------------ #
def _existing_router_arm(queries: list[str]) -> tuple[list[str], list[float]]:
    """First routing decision of the production router, per query.
    Returns (actions, latencies_s). Reuses the router's own LLM turn —
    no production code is modified."""
    import agents.router as router

    preds: list[str] = []
    lats: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        messages = [{"role": "system", "content": router._ROUTER_SYSTEM},
                    {"role": "user", "content": q}]
        routing = router._llm_turn(messages)
        lats.append(time.perf_counter() - t0)
        preds.append((routing or {}).get("action") or "unknown")
    return preds, lats


# ------------------------------------------------------------------ #
# Metrics                                                             #
# ------------------------------------------------------------------ #
def _arm_metrics(name: str, expected: list[str], preds: list[str],
                 abstain: list[bool] | None = None) -> dict:
    n = len(expected)
    abstain = abstain or [False] * n
    accepted = [i for i in range(n) if not abstain[i]]
    correct = [i for i in accepted if preds[i] == expected[i]]

    per_tool_recall, confusion = {}, {t: {u: 0 for u in TOOLS} for t in TOOLS}
    for t in TOOLS:
        own = [i for i in range(n) if expected[i] == t]
        acc = [i for i in own if not abstain[i]]
        k = sum(1 for i in acc if preds[i] == t)
        lo, hi = _clopper_pearson(k, len(acc)) if acc else (0.0, 1.0)
        per_tool_recall[t] = {"k": k, "n": len(acc), "ci95": [lo, hi]}
    for i in range(n):
        if not abstain[i] and expected[i] in confusion:
            confusion[expected[i]][preds[i]] += 1

    gated = len(correct) / len(accepted) if accepted else None
    return {
        "arm": name,
        "top1_accuracy": len(correct) / n,
        "accepted_wrong_tool_rate": (len(accepted) - len(correct)) / n,
        "gated_precision": gated,          # correct among accepted
        "coverage": len(accepted) / n,
        "abstention_rate": 1 - len(accepted) / n,
        "per_tool_recall": per_tool_recall,
        "confusion_matrix": confusion,
    }


def main() -> None:
    freeze = _verify_freeze()
    cal_cases = _load("calibration.json")
    held_cases = _load("heldout.json")

    # disjointness guard — calibration vs held-out, exact duplicates
    cal_q = {c["case"] for c in cal_cases}
    held_q = [c["case"] for c in held_cases]
    overlap = cal_q.intersection(held_q)
    if overlap:
        raise SystemExit(f"calibration/held-out overlap: {sorted(overlap)[:3]}…")

    scorers = {t: make_route_scorer(t) for t in TOOLS}

    # ---- calibration (cfar one-vs-rest) ------------------------------ #
    h0, h1 = _split_routes(cal_cases)
    print(f"calibrating {len(TOOLS)} routes "
          f"(budget pfa={TARGET_PFA}, exploratory)…")
    evidence = cfar.calibrate_from_texts(
        scorers, h0_texts=h0, h1_texts=h1,
        target_pfa=TARGET_PFA,
        scorer_identity={t: {"scorer": "jev", "model": "jev-1.16.0"}
                         for t in TOOLS},
    )
    manifest = evidence.manifest
    thresholds = {t: manifest.thresholds[t] for t in TOOLS}
    print("thresholds:", {t: round(v, 4) for t, v in thresholds.items()})

    # ---- held-out validation (fresh H0, exact CIs) ------------------- #
    v_h0, v_h1 = _split_routes(held_cases)
    report = cfar.validate_from_texts(manifest, scorers,
                                      heldout_h0_texts=v_h0,
                                      h1_texts=v_h1)
    print("\nheld-out validation:")
    print(json.dumps(report.summary, indent=2, default=str))

    # ---- three arms on identical held-out queries ------------------- #
    expected = [c["expected_tool"] for c in held_cases]
    print(f"\nscoring {len(held_q)} held-out queries via Jev…")
    t0 = time.perf_counter()
    dists = score_queries(held_q)
    jev_latency = time.perf_counter() - t0 / len(held_q)

    # arm 2 — Jev argmax
    argmax_preds = [max(d, key=d.get) for d in dists]
    m_argmax = _arm_metrics("jev-argmax", expected, argmax_preds)

    # arm 3 — Jev + cfar: exactly one above threshold → select,
    #         zero or multiple → ABSTAIN (no fallback, ever)
    cfar_preds, abstain = [], []
    for d in dists:
        triggered = [t for t in TOOLS if d[t] >= thresholds[t]]
        if len(triggered) == 1:
            cfar_preds.append(triggered[0])
            abstain.append(False)
        else:
            cfar_preds.append("abstain")
            abstain.append(True)
    m_cfar = _arm_metrics("jev+cfar", expected, cfar_preds, abstain)
    m_cfar["zero_trigger_rate"] = sum(
        1 for d in dists
        if not any(d[t] >= thresholds[t] for t in TOOLS)) / len(dists)
    m_cfar["multi_trigger_rate"] = sum(
        1 for d in dists
        if sum(1 for t in TOOLS if d[t] >= thresholds[t]) > 1) / len(dists)

    # arm 1 — existing router
    print("routing held-out queries through the existing router…")
    router_preds, router_lats = _existing_router_arm(held_q)
    m_router = _arm_metrics("existing-router", expected, router_preds)

    # ---- per-tool false activation (cfar arm, held-out H0) ------------ #
    fa = {}
    for t in TOOLS:
        h0_idx = [i for i, e in enumerate(expected) if e != t]
        k = sum(1 for i in h0_idx if not abstain[i]
                and cfar_preds[i] == t)
        lo, hi = _clopper_pearson(k, len(h0_idx))
        fa[t] = {"k": k, "n": len(h0_idx), "rate": k / len(h0_idx),
                 "ci95": [lo, hi], "budget": TARGET_PFA[t],
                 "over_budget": k / len(h0_idx) > TARGET_PFA[t]}

    # ---- review / missing-context set: all three arms ----------------- #
    review_p = _DATASETS / "review_missing_context.json"
    review_out = {}
    if review_p.exists():
        review = json.loads(review_p.read_text())
        r_queries = [c["case"] for c in review]
        print(f"\nreview/missing-context set ({len(r_queries)} cases, "
              "no accuracy judgment):")
        r_dists = score_queries(r_queries)
        r_argmax = [max(d, key=d.get) for d in r_dists]
        r_winners = [max(d.values()) for d in r_dists]
        r_router, _ = _existing_router_arm(r_queries)
        r_cfar, r_abst = [], []
        for d in r_dists:
            trig = [t for t in TOOLS if d[t] >= thresholds[t]]
            r_cfar.append(trig[0] if len(trig) == 1 else "abstain")
            r_abst.append(len(trig) != 1)
        confident_mc = [
            {"case": c["case"], "kind": c["kind"], "arm": "jev-argmax",
             "choice": p, "winner": w}
            for c, p, w in zip(review, r_argmax, r_winners)
            if c["kind"] == "missing_context" and w >= 0.90
        ]
        confident_mc += [
            {"case": c["case"], "kind": c["kind"], "arm": "jev+cfar",
             "choice": p, "winner": max(d.values())}
            for c, p, d, a in zip(review, r_cfar, r_dists, r_abst)
            if c["kind"] == "missing_context" and not a
            and max(d.values()) >= 0.90
        ]
        review_out = {
            "per_case": [
                {"case": c["case"], "kind": c["kind"],
                 "router_action": ra, "argmax": am, "argmax_winner": w,
                 "cfar": cf, "cfar_abstained": ab, "distribution": d}
                for c, ra, am, w, cf, ab, d in zip(
                    review, r_router, r_argmax, r_winners, r_cfar,
                    r_abst, r_dists)
            ],
            "confident_missing_context_failures": confident_mc,
        }
        print(f"  confident missing-context failures (winner ≥ 0.90): "
              f"{len(confident_mc)}")
        for f in confident_mc:
            print(f"    [{f['arm']}] {f['case']!r} → {f['choice']} "
                  f"({f['winner']:.3f})")

    # ---- report ------------------------------------------------------ #
    out = {
        "frozen": {
            "jev_model": "jev-1.16.0",
            "target_pfa": TARGET_PFA,
            "budget_status": "exploratory pilot only — not a standard "
                             "budget, no system-wide guarantee claimed",
            "cfar_arm_policy": "zero/multiple triggers → abstain, no "
                               "fallback to argmax or router",
            "claim_scope": "conditional single-tool routing — the "
                           "review/missing-context set is evaluated "
                           "separately and excluded from calibration",
            "freeze_manifest": freeze,
        },
        "thresholds": thresholds,
        "heldout_validation_summary": report.summary,
        "arms": [m_router, m_argmax, m_cfar],
        "boundary_pair_errors": {
            f"{a}<->{b}": [
                {"case": held_cases[i]["case"],
                 "expected": expected[i], "predicted": preds[i]}
                for i in range(len(expected))
                if (expected[i], preds[i]) in [(a, b), (b, a)]
            ] for a, b in BOUNDARY_PAIRS
        },
        "review_missing_context": review_out,
        "false_activation_heldout": fa,
        "latency": {
            "jev_per_query_s": jev_latency,
            "router_p50_s": sorted(router_lats)[len(router_lats) // 2],
            "router_p95_s": sorted(router_lats)[int(len(router_lats) * 0.95)],
        },
    }
    _ARTIFACTS.mkdir(exist_ok=True)
    (_ARTIFACTS / "pilot_report.json").write_text(
        json.dumps(out, indent=2, default=str))
    print("\n=== ARMS ===")
    for m in out["arms"]:
        print(f"{m['arm']}: top1={m['top1_accuracy']:.1%} "
              f"coverage={m['coverage']:.1%} "
              f"gated_precision="
              f"{m['gated_precision'] if m['gated_precision'] is not None else 'n/a'}")
    print("\nfalse activation (held-out H0):")
    for t, v in fa.items():
        print(f"  {t}: {v['rate']:.1%} CI95=[{v['ci95'][0]:.1%}, "
              f"{v['ci95'][1]:.1%}] budget={v['budget']:.0%} "
              f"over_budget={v['over_budget']}")
    print("\nartifact: artifacts/pilot_report.json")
    print("NOTE: over_budget fails the pilot; inconclusive is not a pass.")


if __name__ == "__main__":
    main()
