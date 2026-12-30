# evals/calibrate_gates.py
#
# cfar calibration workflow for the two pre-pipeline Jev gates:
#
#   1. plan_pfa        — the held-out sample size a conclusive verdict needs
#   2. score           — Jev Noul probabilities over H0/H1 (cached on disk)
#   3. calibrate       — system_pfa=0.05 split across routes (Sidak);
#                        thresholds recorded with prompts + scorer identity
#   4. validate        — held-out split (cfar refuses calibration overlap);
#                        verdicts are exact Clopper-Pearson
#
# Usage:
#   python evals/calibrate_gates.py            # calibrate + validate + save
#   python evals/calibrate_gates.py --score-only   # (re)fill the score cache
#
# Writes one self-contained manifest per route (loaded at runtime by
# agents/gates.py):
#   config/gate_out_of_scope.json
#   config/gate_rewrite_skip.json

from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cfar import calibrate_from_texts, plan_pfa, validate_from_texts  # noqa: E402
from cfar import CalibrationManifest  # noqa: E402

from utils.jev_client import JEV_MODEL, jev_noul  # noqa: E402
from evals.gate_datasets import (  # noqa: E402
    gate_datasets, heldout_text_plan, split_calibrate_heldout,
)

MANIFEST_PATHS = {
    "out_of_scope": REPO / "config" / "gate_out_of_scope.json",
    "rewrite_skip": REPO / "config" / "gate_rewrite_skip.json",
}
CACHE_PATH = REPO / "evals" / ".gate_scores_cache.json"
# Per-route PFA budgets. Product decision (production FP "compare De Lange
# et Safonov", Dec 2025): the scope gate must NOT block legitimate queries —
# a leaked out-of-scope query costs one router turn (the router refuses
# gracefully), while a blocked legitimate query breaks the UX. Jev's coarse
# probability atoms + wobble mean the threshold must sit ABOVE the entire
# legitimate chronic band, so out_of_scope uses a near-zero-exceedance
# budget (0.002 x 339 calib texts < 1 → cfar places the threshold above the
# calibration H0 max); junk scores 0.5-0.99, so recall is unaffected.
# rewrite_skip keeps 0.02 (disabled by default anyway).
ROUTE_PFA = {"out_of_scope": 0.002, "rewrite_skip": 0.02}

# The scorer prompts are versioned templates (prompts/gate_*_v0.1.j2)
# loaded through the SAME runtime loader — single source of truth. The
# rendered text is part of the calibrated artifact; editing a template
# makes the manifest stale and requires rerunning this script.
from agents.gates import gate_instructions  # noqa: E402

GATE_INSTRUCTIONS = {route: gate_instructions(route)
                     for route in ("out_of_scope", "rewrite_skip")}

SCORER_IDENTITY = {
    route: {"model": JEV_MODEL, "channel": "noul_probability",
            "provider": "typesafe"}
    for route in GATE_INSTRUCTIONS
}


# ---------------------------------------------------------------------------
# Scoring with an on-disk cache (reruns must not re-pay API calls)
# ---------------------------------------------------------------------------

def _cache_key(route: str, text: str) -> str:
    h = hashlib.sha256(f"{JEV_MODEL}|{GATE_INSTRUCTIONS[route]}|{text}".encode())
    return h.hexdigest()


def _load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text())
    return {}


def score_fn(route: str):
    def fn(texts):
        cache = _load_cache()
        scores = []
        misses = []
        for t in texts:
            key = _cache_key(route, t)
            if key in cache:
                scores.append(cache[key])
            else:
                misses.append((t, key))
        if misses:
            print(f"  [{route}] scoring {len(misses)} new texts with Jev…")
            for i, (t, key) in enumerate(misses, 1):
                cache[key] = jev_noul(t, GATE_INSTRUCTIONS[route])
                scores.append(cache[key])
                if i % 25 == 0:
                    print(f"    {i}/{len(misses)}")
                    CACHE_PATH.write_text(json.dumps(cache, indent=1))
            CACHE_PATH.write_text(json.dumps(cache, indent=1))
        return scores
    return fn


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------

def main() -> int:
    only_score = "--score-only" in sys.argv
    datasets = gate_datasets()
    heldout_plan = heldout_text_plan()

    # ---- 1. Plan: what a conclusive validation needs ----
    plan = plan_pfa(max(ROUTE_PFA.values()))
    print(plan.summary())

    # ---- 2. Split (whole groups; cfar refuses calibration overlap) ----
    cal, held = {}, {}
    for route, classes in datasets.items():
        cal[route] = {}
        held[route] = {}
        for cls, entries in classes.items():
            c, h = split_calibrate_heldout(entries, heldout_plan)
            cal[route][cls] = c
            held[route][cls] = h
        print(f"[{route}] calibrate: h0={len(cal[route]['h0'])} h1={len(cal[route]['h1'])} | "
              f"held-out: h0={len(held[route]['h0'])} h1={len(held[route]['h1'])}")

    scorers = {route: score_fn(route) for route in datasets}

    # Pre-score everything (fills the cache once; validation reuses it)
    for route in datasets:
        scorers[route](cal[route]["h0"] + cal[route]["h1"]
                       + held[route]["h0"] + held[route]["h1"])
    if only_score:
        print("score cache filled — rerun without --score-only to calibrate")
        return 0

    # ---- 3. Calibrate: one self-contained manifest per route ----
    for route in datasets:
        evidence = calibrate_from_texts(
            {route: scorers[route]},
            {route: cal[route]["h0"]},
            h1_texts={route: cal[route]["h1"]},
            target_pfa={route: ROUTE_PFA[route]},
            prompts={route: GATE_INSTRUCTIONS[route]},
            scorer_identity={route: SCORER_IDENTITY[route]},
            score_semantics="probability",
            decision_scope="pre_pipeline_gate",
        )
        path = MANIFEST_PATHS[route]
        path.parent.mkdir(parents=True, exist_ok=True)
        evidence.save_manifest(str(path))
        art = evidence.manifest.routes[route]
        print(f"[{route}] threshold={art.threshold:.4f} "
              f"(target PFA {art.target_pfa:.4f}, n={art.n_samples}, "
              f"H1 recall={art.h1_recall:.2f})")
        print(f"manifest saved → {path}")

    # ---- 4. Validate each route on its held-out split ----
    for route in datasets:
        manifest = CalibrationManifest.load(str(MANIFEST_PATHS[route]))
        report = validate_from_texts(
            manifest,
            {route: scorers[route]},
            {route: held[route]["h0"]},
            h1_texts={route: held[route]["h1"]},
            prompts={route: GATE_INSTRUCTIONS[route]},
            scorer_identity={route: SCORER_IDENTITY[route]},
        )
        print(f"\n===== {route} =====")
        print(report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
