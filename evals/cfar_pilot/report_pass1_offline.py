# evals/cfar_pilot/report_pass1_offline.py
#
# OFFLINE report generator for the accidental pass 1 (incident marker:
# accidental_unapproved).  Reads ONLY the preserved exploration cache,
# ledger, incident log, and snapshot — ZERO hosted calls, ZERO cache
# writes.  The report is an EXPLORATORY artifact and carries the
# incident marker: it is never confirmatory evidence.
#
# Owner corrections implemented (2026-12-23):
#   1. provenance — offline_report_authorization is PENDING; the
#      actual conditional owner decision is quoted; the audit
#      artifacts are referenced by hash.  A provenance string is not
#      owner authorization.
#   2. snapshot pinning — the as-run prompt hash, snapshot input
#      hashes, and scorer identity are VERIFIED before anything is
#      read; any drift refuses to run (no mixing old distributions
#      with a new prompt or code identity).
#   3. joint vs per-route calibratability are reported SEPARATELY:
#      joint six-route feasibility per target, plus per-route
#      calibration (thresholds where estimable, failure reason where
#      not).
#   4. abstention is a HYPOTHESIS — top-1 margins and risk-coverage
#      curves are computed from the preserved distributions; no
#      "errors are abstainable" finding is claimed from n=2 errors,
#      and the disputed similar label is flagged for adjudication.
#
# Owner sign-off (2026-12-23): the corrected report is ACCEPTED as
# the pass-1 offline exploratory record, with two annotations
# applied below (analyze @ PFA 0.05 is over target — calibratable
# does not mean the budget was met; trend's failure class is tail
# extraction despite separated scores, not constant-H0 saturation)
# and the Yamal label adjudicated (similar stands; the analyze
# prediction remains a model error).  Acceptance does not authorize
# the original run, validate generalization, or authorize pass 2.
#
# The ledger's owner-specified terminal status
# (scoring_completed_calibration_failed) is NOT modified; provenance
# records are appended to the append-only incident log.
#
# Run:  cd evals/cfar_pilot && python -m report_pass1_offline

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cfar
import cfar.exceptions

from run_exploration import (TARGET_PFAS, _assert_heldout_clean,
                             _diagnostics, _exp_cache_path, _exp_scorer,
                             _load_allowlist, _route_spread,
                             _snapshot_hashes)
from run_pilot import SCORER_IDENTITY, _split_routes
from tool_options import (ADAPTER_VERSION, JEV_MODEL,
                          canonical_prompt_content, prompt_hash)

_HERE = Path(__file__).parent
_EXP = _HERE / "artifacts" / "exploration"

# as-run provenance (verified against the ledger + snapshot below)
PROMPT_SHA = "fa85a77704456dee"
SNAP_SHA = "98370dfb1387fc37"

AUDIT_SCRIPT_SHA = "27e8202de5710eba"
AUDIT_OUTPUT_SHA = "af3a2f5837b8159f"

OWNER_DECISION_QUOTED = (
    "My call: preserve the data and permit offline analysis only. Do "
    "not void it or spend another 198 calls. This is option 1 only "
    "after the raw ledger is audited; until then, hold under option 3. "
    "The accidental run was a real authorization violation. "
    "Respecting the 250-attempt ceiling does not retroactively "
    "authorize it. The report must carry an accidental_unapproved "
    "incident marker, not be presented as an approved pass 1. ... I "
    "would not sign off the report yet.")

OWNER_ACCEPTANCE_QUOTED = (
    "Accept the corrected report as the pass-1 offline exploratory "
    "record, based on the supplied clean audit. Keep "
    "accidental_unapproved: true. This does not authorize the "
    "original run, validate generalization, or authorize pass 2.")

E1_CONCLUSION = (
    "With the current cfar estimator (0.5.1) and this 60-case "
    "calibration sample: joint six-route calibration is infeasible — "
    "the estimator aborts when any route's H0 is constant. Per-route "
    "calibration succeeds for analyze and discover; compare, "
    "similar, and shortlist fail with constant H0 point masses; "
    "trend fails tail extraction (its H0 holds only two distinct "
    "values — fewer than 2 exceedances at PFA 0.05 with n=50). This "
    "does not establish a general cfar limitation. Saturation source, "
    "prompt elicitation, smoothing, estimator configuration, and "
    "larger per-route H0 samples are precisely the open questions "
    "for offline analysis and pass 2. Owner annotations (2026-12-23): "
    "analyze @ PFA 0.05 is over target (reference PFA 0.06 > 0.05) — "
    "calibratable does not mean the budget was met; trend's failure "
    "is tail extraction despite separated scores (H0 max 0.01 vs H1 "
    "min 0.66), not constant-H0 saturation; all thresholds remain "
    "exploratory (10 H1 / 50 H0 per route, wide intervals, in-sample "
    "recall).")

ABSTENTION_HYPOTHESIS = (
    "HYPOTHESIS, not a finding: the two dev_hard errors sit low in "
    "the winner ranking, so a calibrated abstention threshold MIGHT "
    "remove them — but two errors cannot establish this, no "
    "calibrated threshold exists on this sample for the failing "
    "routes, and the risk-coverage curves below quantify the "
    "coverage cost any threshold would impose. The second error's "
    "similar label was adjudicated by the owner (2026-12-23): "
    "similar stands; the analyze prediction remains a model error.")


# ------------------------------------------------------------------ #
# Snapshot pinning — refuse on any drift (owner correction 2)          #
# ------------------------------------------------------------------ #
def _verify_pinned_inputs() -> None:
    if prompt_hash() != PROMPT_SHA:
        raise SystemExit("prompt file no longer matches the as-run "
                         f"prompt {PROMPT_SHA} — refusing to mix old "
                         "distributions with a new prompt identity")
    snap_p = _EXP / "snapshots" / f"{SNAP_SHA}.json"
    if not snap_p.exists():
        raise SystemExit(f"as-run snapshot {SNAP_SHA} is missing")
    snap = json.loads(snap_p.read_text())
    current = _snapshot_hashes()
    for f in ("EXPLORATION_PROTOCOL.md", "datasets/calibration.json",
              "datasets/dev.json", "datasets/dev_hard.json",
              "jev_client.py", "tool_options.py"):
        if snap["inputs"][f] != current[f]:
            raise SystemExit(f"input changed since the pass: {f} "
                             f"({snap['inputs'][f]} -> {current[f]})")
    for t, ident in SCORER_IDENTITY.items():
        if (ident["model"] != JEV_MODEL
                or ident["adapter"] != ADAPTER_VERSION):
            raise SystemExit("scorer identity drifted from the "
                             "snapshot-pinned model/adapter")
    ledger = json.loads((_EXP / "ledger.json").read_text())
    if ledger["passes"]["1"]["snapshot_sha"] != SNAP_SHA:
        raise SystemExit("ledger snapshot disagrees with the as-run "
                         "snapshot")


# ------------------------------------------------------------------ #
# Margin analysis + risk-coverage (owner correction 4)                  #
# ------------------------------------------------------------------ #
def _margin_analysis(cases: list[dict], dists: list[dict]) -> dict:
    ok = [max(d, key=d.get) == c["expected_tool"]
          for c, d in zip(cases, dists)]
    winners = [max(d.values()) for d in dists]
    margins = [sorted(d.values())[-1] - sorted(d.values())[-2]
               for d in dists]

    def curve(score: list[float]) -> list[dict]:
        order = sorted(range(len(ok)), key=lambda i: -score[i])
        pts = []
        for cov in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0):
            k = max(1, int(round(cov * len(order))))
            pts.append({"coverage": cov, "n": k,
                        "accuracy": sum(1 for i in order[:k]
                                        if ok[i]) / k})
        return pts

    sm = sorted(margins)
    errors = []
    for i, (c, d) in enumerate(zip(cases, dists)):
        if not ok[i]:
            errors.append({
                "case": c["case"], "expected": c["expected_tool"],
                "predicted": max(d, key=d.get),
                "winner": winners[i], "margin": margins[i],
                "winner_rank_from_bottom": 1 + sum(
                    1 for w in winners if w < winners[i])})
    return {"n": len(ok), "accuracy": sum(ok) / len(ok),
            "margin_summary": {"min": min(margins),
                               "median": sm[len(sm) // 2],
                               "max": max(margins)},
            "risk_coverage_by_winner": curve(winners),
            "risk_coverage_by_margin": curve(margins),
            "errors": errors}


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #
def main() -> None:
    _verify_pinned_inputs()
    allowlist = _load_allowlist()
    by_query = {}
    for _, c in allowlist:
        by_query[c["case"]] = json.loads(
            _exp_cache_path(c["case"], PROMPT_SHA).read_text())

    # guards re-verified offline before the report is written
    _assert_heldout_clean([PROMPT_SHA], scan_log=True)

    ledger = json.loads((_EXP / "ledger.json").read_text())
    p1 = ledger["passes"]["1"]
    assert p1["status"] == "scoring_completed_calibration_failed"
    incidents = [json.loads(l) for l in
                 (_EXP / "incident_log.jsonl").read_text().splitlines()
                 if l.strip()]
    correction = next(r for r in incidents
                      if r["type"] == "ledger_correction")

    recs = [json.loads(l) for l in
            (_EXP / "attempts.jsonl").read_text().splitlines()
            if l.strip()]
    in_tok = sum(r["input_tokens"] for r in recs)
    out_tok = sum(r["output_tokens"] for r in recs)
    retries = sum(1 for r in recs
                  if r.get("is_retry", r.get("attempt", 1) > 1))

    cal_cases = [c for s, c in allowlist if s == "calibration"]
    h0, h1 = _split_routes(cal_cases)
    route_spread = _route_spread(cal_cases, by_query)
    prompt_content = canonical_prompt_content()
    tools = sorted(SCORER_IDENTITY)

    # ---- joint six-route feasibility per target ---------------------- #
    joint = {}
    for target in TARGET_PFAS:
        try:
            cfar.calibrate_from_texts(
                {t: _exp_scorer(t, by_query) for t in tools},
                h0_texts=h0, h1_texts=h1,
                target_pfa={t: target for t in tools},
                prompts={t: prompt_content for t in tools},
                scorer_identity=SCORER_IDENTITY)
            joint[str(target)] = {"joint_calibration_feasible": True}
        except (cfar.exceptions.ValidationError,
                cfar.exceptions.CalibrationError) as e:
            joint[str(target)] = {"joint_calibration_feasible": False,
                                 "reason": f"{type(e).__name__}: {e}"}

    # ---- per-route calibration per target ---------------------------- #
    per_route = {}
    for route in tools:
        per_route[route] = {}
        for target in TARGET_PFAS:
            try:
                ev = cfar.calibrate_from_texts(
                    {route: _exp_scorer(route, by_query)},
                    h0_texts={route: h0[route]},
                    h1_texts={route: h1[route]},
                    target_pfa={route: target},
                    prompts={route: prompt_content},
                    scorer_identity={route: SCORER_IDENTITY[route]})
                ra = ev.manifest.routes[route]
                per_route[route][str(target)] = {
                    "calibratable": True,
                    "threshold": ra.threshold,
                    "ci95": [ra.ci_low, ra.ci_high],
                    "reference_pfa": ra.reference_pfa,
                    # owner annotation (2026-12-23): calibratable does
                    # not mean the false-alarm budget was met — flag
                    # entries whose reference PFA exceeds the target.
                    "over_target": bool(ra.reference_pfa > target),
                    "h1_recall": ra.h1_recall,
                    "method": ra.method, "n_samples": ra.n_samples}
            except (cfar.exceptions.ValidationError,
                    cfar.exceptions.CalibrationError) as e:
                spread = route_spread[route]
                entry = {
                    "calibratable": False,
                    "reason": f"{type(e).__name__}: {e}",
                    # owner annotation (2026-12-23): trend's failure
                    # is tail extraction DESPITE separated scores,
                    # not constant-H0 saturation.
                    "failure_class": (
                        "constant_h0_saturation"
                        if spread["h0_constant"] else
                        "tail_extraction_despite_separated_scores"),
                }
                if not spread["h0_constant"]:
                    entry["score_separation"] = {
                        "h0_max": spread["h0_max"],
                        "h1_min": spread["h1_min"]}
                per_route[route][str(target)] = entry

    # ---- diagnostics + margin analysis (in-sample) -------------------- #
    diags, margins = {}, {}
    for name in ("calibration", "dev", "dev_hard"):
        cases = [c for s, c in allowlist if s == name]
        dists = [by_query[c["case"]] for c in cases]
        diags[name] = _diagnostics(cases, dists)
        margins[name] = _margin_analysis(cases, dists)

    all_dists = list(by_query.values())
    ts = datetime.now(timezone.utc).isoformat()
    report = {
        "exploratory": True,
        "accidental_unapproved": True,
        "offline_report_authorization": "accepted",
        "owner_acceptance_quoted": OWNER_ACCEPTANCE_QUOTED,
        "acceptance_scope": (
            "accepted as the pass-1 offline exploratory record only — "
            "does not authorize the original run, validate "
            "generalization, or authorize pass 2"),
        "owner_decision_quoted": OWNER_DECISION_QUOTED,
        "audit_artifacts": {
            "script": {"path": "pass_1_audit.py",
                       "sha256_16": AUDIT_SCRIPT_SHA},
            "output": {"path": "pass_1_audit_output.txt",
                        "sha256_16": AUDIT_OUTPUT_SHA,
                        "verdict": "AUDIT: CLEAN"},
        },
        "incident": {
            "marker": "accidental_unapproved",
            "cause": correction["cause"],
            "owner_decision": correction["owner_decision"],
            "incident_log": "incident_log.jsonl",
            "ledger_status": p1["status"],
            "note": ("respected caps do not authorize; this pass was "
                     "never approved and is preserved solely because "
                     "useful data exist — hosted responses are not "
                     "guaranteed deterministic, so the data cannot be "
                     "reproduced by re-running"),
        },
        "pass": 1,
        "prompt_sha": PROMPT_SHA,
        "snapshot_sha": SNAP_SHA,
        "model": JEV_MODEL,
        "allowlist": {"calibration": 60, "dev": 60, "dev_hard": 78,
                      "total": 198},
        "calls": {
            "attempts": len(recs),
            "http_200": sum(1 for r in recs
                            if r["http_status"] == 200),
            "retries": retries,
            "cap_attempts": p1["cap_attempts"],
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": None,
            "cost_note": "pricing rates not yet supplied by the owner",
            "attempt_log": "attempts.jsonl",
        },
        "e1_conclusion": E1_CONCLUSION,
        "joint_calibration": joint,
        "per_route_calibration": per_route,
        "per_route_calibration_notes": {
            "over_target": (
                "analyze @ PFA 0.05 carries over_target: true — its "
                "reference PFA (0.06) exceeds the proposed 0.05 "
                "target. 'Calibratable' does not mean the "
                "false-alarm budget was met."),
            "trend_failure_class": (
                "trend's failure is tail extraction DESPITE separated "
                "scores (H0 max 0.01 vs H1 min 0.66) — not constant-H0 "
                "saturation; softening its probabilities is not the "
                "obvious fix."),
            "thresholds_exploratory": (
                "every threshold remains exploratory: each route has "
                "only 10 H1 and 50 H0 calibration cases, wide "
                "intervals, and in-sample recall."),
        },
        "route_spread": route_spread,
        "abstention_hypothesis": {
            "statement": ABSTENTION_HYPOTHESIS,
            "label_adjudications": [{
                "case": "Un Yamal pour notre équipe, ça existe ?",
                "label": "similar",
                "adjudicated_by": "owner (2026-12-23)",
                "rationale": (
                    "'Un Yamal' uses Yamal as an archetype and "
                    "'ça existe ?' asks whether another player "
                    "matching that profile exists — it is not asking "
                    "whether Yamal himself fits the team. Rule 4; "
                    "consistent with the existing 'Find me the next "
                    "Bellingham' label."),
                "contrast_pair": {
                    "Un Yamal pour notre équipe, ça existe ?":
                        "similar",
                    "Yamal est-il le bon profil pour notre équipe ?":
                        "analyze",
                },
                "model_error_stands": (
                    "the pass-1 analyze prediction remains a model "
                    "error; the pair was added to the router prompt "
                    "(v0.2) and the labeling guide because 'one named "
                    "player = analyze' was ambiguous"),
            }],
        },
        "margin_analysis": margins,
        "saturation": {
            "distinct_distributions": len(
                {json.dumps(d, sort_keys=True) for d in all_dists}),
            "winners_ge_098": sum(1 for d in all_dists
                                  if max(d.values()) >= 0.98),
            "n": len(all_dists),
        },
        "diagnostics": diags,
        "statistics_honesty": (
            "calibration coverage is in-sample; dev/dev_hard are "
            "tuning data under prompt iteration; all accuracy numbers "
            "are diagnostics, not generalization estimates; tranche-2 "
            "sizing must use conservative cluster-aware interval "
            "widths"),
        "generated_at": ts,
        "generator": ("report_pass1_offline.py — zero hosted calls, "
                      "reads preserved artifacts only, snapshot-"
                      "pinned"),
    }
    out = _EXP / "pass_1_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))

    # append-only provenance (owner sign-off, 2026-12-23)
    with (_EXP / "incident_log.jsonl").open("a") as f:
        f.write(json.dumps({
            "ts": ts, "type": "report_accepted", "pass": "1",
            "report": "pass_1_report.json",
            "owner_acceptance_quoted": OWNER_ACCEPTANCE_QUOTED,
            "scope": ("accepted as the pass-1 offline exploratory "
                      "record only — does not authorize the original "
                      "run, validate generalization, or authorize "
                      "pass 2"),
            "annotations": [
                "analyze @ PFA 0.05: over_target true (reference PFA "
                "0.06 > 0.05) — calibratable does not mean the "
                "budget was met",
                "trend failure class: tail extraction despite "
                "separated scores (H0 max 0.01, H1 min 0.66), not "
                "constant-H0 saturation",
                "thresholds remain exploratory (10 H1 / 50 H0 per "
                "route, wide intervals, in-sample recall)",
            ],
            "label_adjudication": (
                "Yamal case remains similar (rule 4, archetype "
                "reading); the analyze prediction stands as a model "
                "error; contrast pair added to the router prompt "
                "(v0.2) and the labeling guide"),
        }, ensure_ascii=False) + "\n")

    print(f"report written: {out}")
    print("  authorization: ACCEPTED (owner 2026-12-23; offline "
          "record only — no run/generalization/pass-2 authorization)")
    print(f"  calls: {len(recs)} attempts, "
          f"{report['calls']['http_200']} HTTP 200, "
          f"{retries} retries, {in_tok}/{out_tok} tokens")
    print("  joint calibration: "
          + ", ".join(f"{t}={'feasible' if v['joint_calibration_feasible'] else 'INFEASIBLE'}"
                      for t, v in joint.items()))
    print("  per-route (target 0.05):")
    for route in tools:
        r05 = per_route[route]["0.05"]
        if r05["calibratable"]:
            flag = (" OVER TARGET" if r05["over_target"] else "")
            print(f"    {route}: threshold={r05['threshold']:.4f} "
                  f"CI=[{r05['ci95'][0]:.4f}, {r05['ci95'][1]:.4f}] "
                  f"ref_pfa={r05['reference_pfa']:.3f}{flag}")
        else:
            print(f"    {route}: NOT calibratable "
                  f"[{r05['failure_class']}] — {r05['reason']}")
    dh = margins["dev_hard"]
    print(f"  dev_hard risk-coverage (by winner): "
          + ", ".join(f"{p['coverage']:.0%}->{p['accuracy']:.1%}"
                      for p in dh["risk_coverage_by_winner"]))
    for e in dh["errors"]:
        print(f"  error: {e['case']!r} winner={e['winner']:.2f} "
              f"margin={e['margin']:.2f} "
              f"rank_from_bottom={e['winner_rank_from_bottom']}/{dh['n']}")


if __name__ == "__main__":
    main()
