# evals/cfar_pilot/estimator_bakeoff.py
#
# OFFLINE estimator bake-off (owner item 1, 2026-12-23): compare the
# cfar EVT estimator (arm A) against an explicitly versioned
# nonparametric fallback (arm B, "nonparam-v1") on the PRESERVED
# pass-1 scores.  ZERO hosted calls: the EVT arm is read from the
# ACCEPTED pass-1 report (pinned artifact), the scores from the
# preserved exploration cache under the as-run prompt/adapter.
#
# Owner framing (binding): constant-zero H0 is not itself an
# estimator bug — with H1 well above zero the observed classes are
# perfectly separated; EVT simply cannot extract a tail from a point
# mass.  The fallback must report finite-sample uncertainty, not
# manufacture a precise 0.05 threshold: at n=50 H0, even zero
# observed exceedances gives a 95% upper bound of ~5.82%, so a 0.05
# target is NOT certifiable on this sample regardless of estimator.
#
# Run:  cd evals/cfar_pilot && python -m estimator_bakeoff

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from scipy import stats

from run_exploration import _exp_cache_path, _load_allowlist
from run_pilot import _split_routes
from tool_options import JEV_MODEL

_HERE = Path(__file__).parent
_EXP = _HERE / "artifacts" / "exploration"

# as-run provenance (pass 1) — verified before anything is read
PROMPT_SHA_V1 = "fa85a77704456dee"
ADAPTER_V1 = "tool-router-v0.1"
SNAP_SHA_V1 = "98370dfb1387fc37"
ATTEMPTS_SHA256 = ("54f26ff4e6a918d4a12bc6054eaea420bd0ee2a35372dd"
                   "f00a930e31e47a6713")

FALLBACK_VERSION = "nonparam-v1"
TARGET = 0.05
CONF = 0.95

FALLBACK_METHOD = (
    "nonparam-v1: empirical exceedance counting.  For a route with "
    "H0 scores S0 (negatives) and H1 scores S1 (positives), the "
    "zero-exceedance threshold is max(S0) — any cutoff above it "
    "yields 0/n0 observed false activations.  Finite-sample "
    "uncertainty is the Clopper-Pearson one-sided 95% upper bound "
    "on the exceedance probability; no parametric tail is fitted and "
    "no threshold is manufactured beyond what the sample certifies.")


# ------------------------------------------------------------------ #
# nonparam-v1 primitives (pure, unit-tested)                          #
# ------------------------------------------------------------------ #
def _cp_upper_bound(k: int, n: int, conf: float = CONF) -> float:
    """One-sided Clopper-Pearson upper bound for k exceedances in
    n trials: beta.ppf(conf, k+1, n-k).  k=0 -> 1-(1-conf)^(1/n)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be in [0, n]")
    return float(stats.beta.ppf(conf, k + 1, n - k))


def _min_n_for_target(target: float = TARGET, conf: float = CONF) -> int:
    """Smallest n such that zero exceedances certifies PFA <= target:
    1-(1-conf)^(1/n) <= target."""
    import math
    return int(math.ceil(math.log(1 - conf) / math.log(1 - target)))


def _max_exceedances_certified(n: int, target: float = TARGET,
                               conf: float = CONF) -> int:
    """Largest k whose CP upper bound still meets the target."""
    k = 0
    while k < n and _cp_upper_bound(k, n, conf) <= target:
        k += 1
    return k - 1


def _nonparam_route(h0: list[float], h1: list[float],
                    target: float = TARGET, conf: float = CONF) -> dict:
    """Arm B for one route.  Reports separation, the zero-exceedance
    threshold, its finite-sample bound, and H1 recall — never a
    manufactured target threshold."""
    if not h0 or not h1:
        raise ValueError("route needs both H0 and H1 scores")
    h0_max = max(h0)
    h1_min = min(h1)
    bound = _cp_upper_bound(0, len(h0), conf)
    return {
        "h0_n": len(h0), "h1_n": len(h1),
        "h0_max": h0_max, "h1_min": h1_min,
        "perfectly_separated": h1_min > h0_max,
        "zero_exceedance_threshold": h0_max,
        "threshold_note": ("any cutoff strictly above h0_max yields "
                           "0/n0 observed false activations"),
        "observed_pfa_at_zero_exceedance": 0.0,
        "cp95_upper_bound": bound,
        "certifies_target": bool(bound <= target),
        "h1_recall_at_zero_exceedance": (
            sum(1 for s in h1 if s > h0_max) / len(h1)),
    }


# ------------------------------------------------------------------ #
# Pinned-input verification — refuse on any drift                     #
# ------------------------------------------------------------------ #
def _verify_pinned() -> dict:
    prompt_p = _HERE / "prompts" / "tool_router_v0.1.json"
    if not prompt_p.exists():
        raise SystemExit("as-run prompt v0.1 file is missing")
    psha = hashlib.sha256(prompt_p.read_bytes()).hexdigest()[:16]
    if psha != PROMPT_SHA_V1:
        raise SystemExit(f"as-run prompt file drifted: {psha} != "
                         f"{PROMPT_SHA_V1}")
    prompt = json.loads(prompt_p.read_text())
    if prompt["version"] != ADAPTER_V1:
        raise SystemExit("as-run prompt version field drifted")
    att_p = _EXP / "attempts.jsonl"
    asha = hashlib.sha256(att_p.read_bytes()).hexdigest()
    if asha != ATTEMPTS_SHA256:
        raise SystemExit("attempt ledger drifted from the accepted "
                         f"pass-1 state ({asha}) — refusing")
    if not (_EXP / "snapshots" / f"{SNAP_SHA_V1}.json").exists():
        raise SystemExit("as-run snapshot manifest is missing")
    report_p = _EXP / "pass_1_report.json"
    if not report_p.exists():
        raise SystemExit("accepted pass-1 report is missing")
    report = json.loads(report_p.read_text())
    if (report.get("offline_report_authorization") != "accepted"
            or report.get("prompt_sha") != PROMPT_SHA_V1
            or report.get("snapshot_sha") != SNAP_SHA_V1
            or report.get("model") != JEV_MODEL):
        raise SystemExit("pass-1 report is not the accepted, "
                         "pinned record — refusing")
    return report


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #
def main() -> None:
    report = _verify_pinned()
    allowlist = _load_allowlist()
    cal_cases = [c for s, c in allowlist if s == "calibration"]
    h0, h1 = _split_routes(cal_cases)

    by_query = {}
    for _, c in allowlist:
        by_query[c["case"]] = json.loads(
            _exp_cache_path(c["case"], PROMPT_SHA_V1,
                            ADAPTER_V1).read_text())

    # _split_routes returns case TEXTS per route; the scores come from
    # the preserved distributions
    h0_scores = {r: [by_query[c][r] for c in h0[r]] for r in h0}
    h1_scores = {r: [by_query[c][r] for c in h1[r]] for r in h1}

    evt = report["per_route_calibration"]
    routes = {}
    for route in sorted(h0):
        arm_b = _nonparam_route(h0_scores[route], h1_scores[route])
        evt05 = evt[route]["0.05"]
        if evt05["calibratable"]:
            arm_a = {"calibratable": True,
                     "threshold": evt05["threshold"],
                     "ci95": evt05["ci95"],
                     "reference_pfa": evt05["reference_pfa"],
                     "over_target": evt05["over_target"]}
            verdict = ("EVT threshold available (over_target "
                       "flagged); nonparam bound at n=50 cannot "
                       "certify the 0.05 target")
        else:
            arm_a = {"calibratable": False,
                     "failure_class": evt05["failure_class"],
                     "reason": evt05["reason"]}
            if evt05["failure_class"] == "constant_h0_saturation":
                verdict = ("perfectly separated (H1 well above the "
                           "constant-zero H0); EVT cannot extract a "
                           "tail from a point mass — estimator "
                           "degeneracy despite excellent separation; "
                           "nonparam: 0/50 observed, bound 5.82% — "
                           "not certifiable at n=50, tranche-2 450 H0 "
                           "needed")
            else:
                verdict = ("separated scores but too few tail "
                           "exceedances for EVT; nonparam: 0/50 "
                           "observed, bound 5.82% — not certifiable "
                           "at n=50; softening is not the obvious fix")
        routes[route] = {"evt_arm_a": arm_a,
                         "nonparam_arm_b": arm_b,
                         "verdict": verdict}

    ts = datetime.now(timezone.utc).isoformat()
    artifact = {
        "exploratory": True,
        "bakeoff": "offline estimator bake-off on preserved pass-1 "
                   "scores — zero hosted calls",
        "fallback_method": FALLBACK_METHOD,
        "fallback_version": FALLBACK_VERSION,
        "evt_estimator": "cfar 0.5.1 evt_montecarlo (per-route, "
                         "read from the accepted pass-1 report)",
        "pinned_inputs": {
            "prompt_sha256_16": PROMPT_SHA_V1,
            "adapter_version": ADAPTER_V1,
            "snapshot_sha256_16": SNAP_SHA_V1,
            "attempts_sha256": ATTEMPTS_SHA256,
            "model": JEV_MODEL,
        },
        "target_pfa": TARGET,
        "confidence": CONF,
        "finite_sample_notes": {
            "cp95_bound_at_zero_exceedances_n50":
                _cp_upper_bound(0, 50),
            "cp95_bound_at_zero_exceedances_n450":
                _cp_upper_bound(0, 450),
            "min_n_certifying_target_at_zero_exceedances":
                _min_n_for_target(),
            "max_exceedances_certified_at_n450":
                _max_exceedances_certified(450),
            "owner_catch": ("50 H0 cases cannot certify a 0.05 "
                            "false-activation rate at 95% confidence "
                            "even with zero observed activations — "
                            "this strengthens the case for 450 H0 "
                            "per route (tranche-2, cluster-aware "
                            "sizing) rather than softer prompts"),
        },
        "routes": routes,
        "generated_at": ts,
    }
    out = _EXP / "estimator_bakeoff.json"
    out.write_text(json.dumps(artifact, indent=2))

    print(f"bake-off written: {out}")
    print(f"  arms: cfar EVT vs {FALLBACK_VERSION} (target "
          f"{TARGET}, conf {CONF})")
    print(f"  n=50 zero-exceedance bound: "
          f"{_cp_upper_bound(0, 50):.4f} (target NOT certifiable)")
    print(f"  n=450 zero-exceedance bound: "
          f"{_cp_upper_bound(0, 450):.4f}; max certified exceedances "
          f"at n=450: {_max_exceedances_certified(450)}")
    for route, r in routes.items():
        b = r["nonparam_arm_b"]
        sep = ("separated" if b["perfectly_separated"]
               else "NOT separated")
        print(f"  {route}: h0_max={b['h0_max']:.2f} "
              f"h1_min={b['h1_min']:.2f} [{sep}] "
              f"recall={b['h1_recall_at_zero_exceedance']:.2f} "
              f"bound={b['cp95_upper_bound']:.4f} "
              f"certifies={b['certifies_target']}")


if __name__ == "__main__":
    main()
