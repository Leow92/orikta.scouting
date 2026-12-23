#!/usr/bin/env python3
# evals/ab_harness.py
#
# Three-arm A/B harness isolating the final_answer refactor.
# Fully mocked: scripted orchestrator turns (derived from the golden
# expectations), stubbed tools, answer layer stubbed — no network, $0 spend.
#
#   A — legacy router + legacy terminal protocol (finish/final), run in a
#       subprocess inside the pristine legacy worktree pinned at cd72bc9.
#   B — current router + final_answer protocol (source-ID selection).
#   C — classifier-first HYBRID: a golden "classifier" decides the first
#       tool action; the orchestrator plans the remaining turns through
#       the SAME argument/terminal controller as B.  This is a hybrid,
#       NOT a full classifier orchestrator — it isolates the turn/cost
#       structure of classifier-first, not classifier quality.
#
#   A vs B isolates the final_answer refactor.
#   B vs C isolates the classifier-first effect.
#
# Identical across arms: queries, scripted model behaviour (derived from
# the same golden expectations), tool stubs, budgets (MAX_TURNS=6,
# MAX_TOOL_CALLS=4), answer-layer stub, assertion engine (the upgraded
# evals/run_evals._check_case runs on every arm's raw result).
#
# Usage:
#   python evals/ab_harness.py                 # all golden cases
#   python evals/ab_harness.py --filter chain  # subset by id substring
#
# Output: evals/ab_report.json (+ stdout summary).

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

EVALS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from evals.run_evals import MARKERS, _check_case  # noqa: E402

GOLDEN = EVALS_DIR / "golden_queries.json"
DEFAULT_LEGACY_DIR = REPO_ROOT.parent / "orikta.legacy"
LEGACY_BASELINE_COMMIT = "cd72bc9"   # owner-pinned legacy baseline
BOOTSTRAP_ITERS = 2000
BOOTSTRAP_SEED = 13

MODEL_INITIATED_EXITS = {
    "legacy": {"finish_true", "final", "blocked", "out_of_scope"},
    "final_answer": {"final_answer", "blocked", "out_of_scope"},
}
FORCED_EXITS = {"tool_budget_exhausted", "turn_budget_exhausted", "llm_error"}


# ---------------------------------------------------------------------------
# Turn scripting — deterministic "model" behaviour derived from the golden
# expectations, so the only difference between arms is the protocol.
# ---------------------------------------------------------------------------
def _tool_args(action: str, spec: dict) -> dict:
    """Build the LLM-turn args for one tool action from its golden spec."""
    args: dict = {}
    if action == "discover":
        # golden criteria specs are CHECK DIRECTIVES (position_contains:
        # "strik" means the position must contain "strik") — a competent
        # model passes a real position, so translate *_contains to the
        # plain key and pass the directive value through
        crit: dict = {}
        for k, v in spec.get("criteria", {}).items():
            if k.endswith("_contains"):
                crit[k[: -len("_contains")]] = v
            else:
                crit[k] = v
        args["criteria"] = crit
    elif action == "shortlist":
        args["operation"] = spec.get("operation", "view")
        if "players" in spec:
            args["players"] = spec["players"]
    else:
        args["players"] = spec.get("players", [])
        if "league" in spec:
            args["league"] = spec["league"]
    return args


def _lang(case: dict) -> str:
    return "fr" if case["expect"].get("language") == "fr" else "en"


def _guard_turn(case: dict) -> dict:
    return {"thought": "", "action": "out_of_scope",
            "message": "That's outside my scouting scope.",
            "language": _lang(case)}


def _source_ids(case: dict) -> list[str]:
    """final_answer selection: source IDs of the expected-visible outputs,
    in expected order, mapped to their 1-based positions in the action
    sequence (the i-th tool call collects source s{i})."""
    actions = case["expect"]["actions"]
    visible = case["expect"].get("visible") or []
    return [f"s{actions.index(v) + 1}" for v in visible]


def _scripted_turns(case: dict, arm: str) -> list[dict]:
    """Turn sequence per arm.  Guardrail cases terminate identically in all
    arms (out_of_scope exists in both protocols)."""
    expect = case["expect"]
    actions = expect.get("actions") or []
    if not actions:
        return [_guard_turn(case)]

    calls = expect.get("calls", {})
    lang = _lang(case)
    tool_turns = [
        {"thought": "", "action": a, "args": _tool_args(a, calls.get(a, {})),
         "language": lang}
        for a in actions
    ]
    if arm == "A":
        # legacy canonical: the last tool turn carries finish=true and
        # delivers EVERYTHING collected so far (no selection).
        for t in tool_turns[:-1]:
            t["finish"] = False
        tool_turns[-1]["finish"] = True
        return tool_turns
    # B and C: tool turns, then an explicit final_answer selecting sources.
    tool_turns.append({"thought": "", "action": "final_answer",
                       "args": {"source_ids": _source_ids(case)},
                       "language": lang})
    return tool_turns


# ---------------------------------------------------------------------------
# Arm A — legacy worktree subprocess
# ---------------------------------------------------------------------------
# Runs inside ../orikta.legacy with the legacy tree's own code and the
# legacy tree's evals.run_evals stubs (identical at cd72bc9).  JSON in on
# stdin, JSON out on stdout; router logs are captured so stdout stays clean.
_LEGACY_RUNNER = r"""
import contextlib, io, json, os, shutil, sys, tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ORIKTA_SHORTLIST_DB",
                      str(Path(tempfile.mkdtemp()) / "sl.db"))

# importing agents.router builds an HTTP cache under <worktree>/.cache —
# the worktree must stay pristine, so restore its pre-run state on exit
_cache_existed = (ROOT / ".cache").exists()

payload = json.loads(sys.stdin.read())
query, turns = payload["query"], payload["turns"]

import evals.run_evals as RE
import agents.router as ar

calls = []
stubber = RE._make_recorder(calls)

state = {"n": 0}
def scripted_llm(messages):
    state["n"] += 1
    i = state["n"] - 1
    return turns[i] if i < len(turns) else None

synth = {"outputs": [], "tools": []}
def fake_synth(q, outputs, language, output_tools=None, on_delta=None):
    synth["outputs"] = list(outputs)
    synth["tools"] = list(output_tools or [])
    return ""

exits = []
class RT:
    def __init__(self, q, meta=None):
        self.query, self.meta = q, meta or {}
    def add(self, *a, **k):
        pass
    def write(self, exit_reason, **extra):
        exits.append(exit_reason)
        return None

response, language, err = "", "English", None
with patch.object(ar, "_llm_turn", side_effect=scripted_llm), \
     patch.object(ar, "_synthesize_answer", side_effect=fake_synth), \
     patch.object(ar, "Trace", RT), \
     patch.object(ar, "analyze_player", side_effect=stubber("analyze")), \
     patch.object(ar, "compare_players", side_effect=stubber("compare")), \
     patch.object(ar, "similar_players", side_effect=stubber("similar")), \
     patch.object(ar, "discover_players", side_effect=stubber("discover")), \
     patch.object(ar, "shortlist", side_effect=stubber("shortlist")), \
     patch.object(ar, "trend_players", side_effect=stubber("trend")):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            response, language = ar.route_query(query)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"

if not _cache_existed and (ROOT / ".cache").exists():
    shutil.rmtree(ROOT / ".cache", ignore_errors=True)

print(json.dumps({
    "response": response, "language": language, "calls": calls,
    "llm_turns": state["n"], "exit": exits[-1] if exits else None,
    "synthesis_outputs": synth["outputs"], "synthesis_tools": synth["tools"],
    "error": err,
}))
"""


def _assert_legacy_dir(legacy_dir: Path) -> None:
    if not legacy_dir.exists():
        raise SystemExit(f"legacy worktree not found: {legacy_dir}")
    head = subprocess.run(
        ["git", "-C", str(legacy_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if not head.startswith(LEGACY_BASELINE_COMMIT):
        raise SystemExit(
            f"legacy worktree is at {head[:7]}, expected the owner-pinned "
            f"baseline {LEGACY_BASELINE_COMMIT} — refusing to run arm A")


def run_arm_a(case: dict, legacy_dir: Path) -> dict:
    turns = _scripted_turns(case, "A")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", _LEGACY_RUNNER],
        cwd=legacy_dir, input=json.dumps({"query": case["query"],
                                          "turns": turns}),
        capture_output=True, text=True, timeout=120,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    if proc.returncode != 0:
        return {"response": "", "language": "English", "calls": [],
                "llm_turns": 0, "classifier_turns": 0, "exit": None,
                "synthesis_outputs": [], "synthesis_tools": [],
                "latency_ms": latency_ms,
                "error": f"legacy subprocess failed: {proc.stderr[-400:]}"}
    out = json.loads(proc.stdout)
    out["classifier_turns"] = 0
    out["latency_ms"] = latency_ms
    return out


# ---------------------------------------------------------------------------
# Arms B and C — in-process, current router
# ---------------------------------------------------------------------------
class _RecordingTrace:
    """Captures exit reason and guard events without touching disk."""

    def __init__(self, query, meta=None):
        self.query, self.meta = query, meta or {}
        self.events = []

    def add(self, event, **fields):
        self.events.append((event, fields))

    def write(self, exit_reason, **extra):
        self.events.append((exit_reason, extra))
        return None


def run_arm_b(case: dict, classifier_first: bool = False) -> dict:
    """B (classifier_first=False) and C (True).  For C the FIRST _llm_turn
    call is the golden classifier decision — counted separately, never as
    an orchestrator turn."""
    import agents.router as ar
    import evals.run_evals as RE

    arm = "C" if classifier_first else "B"
    turns = _scripted_turns(case, arm)
    calls: list = []
    stubber = RE._make_recorder(calls)

    state = {"n": 0}

    def scripted_llm(messages):
        state["n"] += 1
        i = state["n"] - 1
        return turns[i] if i < len(turns) else None

    synth = {"outputs": [], "tools": []}

    def fake_synth(q, outputs, language, output_tools=None, on_delta=None):
        synth["outputs"] = list(outputs)
        synth["tools"] = list(output_tools or [])
        return ""

    traces: list[_RecordingTrace] = []

    def make_trace(query, meta=None):
        t = _RecordingTrace(query, meta)
        traces.append(t)
        return t

    t0 = time.perf_counter()
    with patch.object(ar, "_llm_turn", side_effect=scripted_llm), \
         patch.object(ar, "_synthesize_answer", side_effect=fake_synth), \
         patch.object(ar, "Trace", make_trace), \
         patch.object(ar, "analyze_player", side_effect=stubber("analyze")), \
         patch.object(ar, "compare_players", side_effect=stubber("compare")), \
         patch.object(ar, "similar_players", side_effect=stubber("similar")), \
         patch.object(ar, "discover_players", side_effect=stubber("discover")), \
         patch.object(ar, "shortlist", side_effect=stubber("shortlist")), \
         patch.object(ar, "trend_players", side_effect=stubber("trend")):
        response, language = ar.route_query(case["query"])
    latency_ms = (time.perf_counter() - t0) * 1000

    events = traces[0].events if traces else []
    exit_reason = next((e[0] for e in reversed(events)
                        if e[0] in ("final_answer", "blocked", "out_of_scope",
                                    "tool_budget_exhausted",
                                    "turn_budget_exhausted", "llm_error")), None)
    source_id_errors = sum(1 for e, _ in events if e == "source_id_error")

    classifier_turns = 1 if (classifier_first and case["expect"].get("actions")) else 0
    return {
        "response": response, "language": language, "calls": calls,
        "llm_turns": state["n"] - classifier_turns,
        "classifier_turns": classifier_turns,
        "exit": exit_reason, "synthesis_outputs": synth["outputs"],
        "synthesis_tools": synth["tools"], "source_id_errors": source_id_errors,
        "latency_ms": latency_ms, "error": None,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _marker_order(text: str) -> list[str]:
    return [a for _, a in sorted(
        (text.find(m), a) for a, m in MARKERS.items() if m in text)]


def _classify_failures(failures: list[str]) -> dict:
    cats = {"sequence": [], "language": [], "missing": [], "unexpected": [],
            "order": [], "no_tools": [], "arguments": []}
    for f in failures:
        if f.startswith("actions:"):
            cats["sequence"].append(f)
        elif f.startswith("language:"):
            cats["language"].append(f)
        elif "missing from final answer" in f:
            cats["missing"].append(f)
        elif "unexpected outputs" in f:
            cats["unexpected"].append(f)
        elif "out of order" in f:
            cats["order"].append(f)
        elif f.startswith("expected no tool calls"):
            cats["no_tools"].append(f)
        else:
            cats["arguments"].append(f)
    return cats


def _metrics(case: dict, result: dict, arm: str) -> dict:
    expect = case["expect"]
    exp_actions = expect.get("actions") or []
    visible = expect.get("visible") or []
    actual_actions = [c["action"] for c in result["calls"]]
    delivered = _marker_order(result["response"])

    failures = _check_case(case, result["calls"], result["response"],
                          result["language"]) if result.get("error") is None \
        else [f"EXCEPTION: {result['error']}"]
    cats = _classify_failures(failures)

    exit_reason = result.get("exit")
    model_exits = MODEL_INITIATED_EXITS[
        "legacy" if arm == "A" else "final_answer"]
    premature = int(bool(exp_actions)
                    and actual_actions != exp_actions
                    and exit_reason in model_exits)
    missed = int(exit_reason in FORCED_EXITS)

    covered = sum(1 for a in visible if a in delivered)
    coverage = covered / len(visible) if visible else float(not delivered)

    synth_text = "\n".join(result.get("synthesis_outputs") or [])
    grounded = int(_marker_order(synth_text) == delivered)

    return {
        "id": case["id"], "arm": arm, "exit": exit_reason,
        "llm_turns": result["llm_turns"],
        "classifier_turns": result.get("classifier_turns", 0),
        "tool_calls": len(actual_actions),
        "first_action_correct": int(
            (actual_actions[0] == exp_actions[0])
            if exp_actions and actual_actions
            else bool(exp_actions) == bool(actual_actions)),
        "sequence_correct": int(actual_actions == exp_actions),
        "argument_correct": int(not cats["arguments"]),
        "language_correct": int(not cats["language"]),
        "visible_ok": int(not (cats["missing"] or cats["unexpected"]
                               or cats["order"])),
        "unexpected_outputs": len(cats["unexpected"]),
        "missing_outputs": len(cats["missing"]),
        "evidence_coverage": coverage,
        "groundedness": grounded,
        "premature_finalization": premature,
        "missed_finalization": missed,
        "source_id_errors": result.get("source_id_errors", 0),
        "source_id_validity": (int(not result.get("source_id_errors", 0))
                               if arm in ("B", "C") else None),
        "latency_ms": round(result.get("latency_ms", 0.0), 2),
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Paired cluster bootstrap
# ---------------------------------------------------------------------------
PAIRED_METRICS = [
    "first_action_correct", "sequence_correct", "argument_correct",
    "visible_ok", "unexpected_outputs", "evidence_coverage", "groundedness",
    "premature_finalization", "missed_finalization", "llm_turns",
    "latency_ms",
]


def _cluster_bootstrap(diffs: list[float], clusters: list[str]) -> dict:
    """Paired mean diff with a cluster-aware 95% CI: resample golden-id
    clusters (id prefix before the first '-') with replacement."""
    by_cluster: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        by_cluster.setdefault(c, []).append(i)
    names = sorted(by_cluster)
    rng = random.Random(BOOTSTRAP_SEED)
    means = []
    for _ in range(BOOTSTRAP_ITERS):
        sample = []
        for _ in names:
            c = rng.choice(names)
            sample.extend(diffs[i] for i in by_cluster[c])
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = means[int(0.025 * BOOTSTRAP_ITERS)]
    hi = means[min(int(0.975 * BOOTSTRAP_ITERS), BOOTSTRAP_ITERS - 1)]
    return {"mean_diff": sum(diffs) / len(diffs), "ci95": [lo, hi]}


def _paired(rows_x: list[dict], rows_y: list[dict]) -> dict:
    """Paired diffs y − x, per metric, aligned by golden case id."""
    yx = {r["id"]: r for r in rows_x}
    matched = [r for r in rows_y if r["id"] in yx]
    clusters = [r["id"].split("-")[0] for r in matched]
    out = {}
    for m in PAIRED_METRICS:
        diffs = [r[m] - yx[r["id"]][m] for r in matched]
        out[m] = _cluster_bootstrap(diffs, clusters)
    return out


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run(filter_str: str | None = None,
         legacy_dir: Path = DEFAULT_LEGACY_DIR,
         out_path: Path = EVALS_DIR / "ab_report.json") -> int:
    _assert_legacy_dir(legacy_dir)

    cases = json.loads(GOLDEN.read_text())
    if filter_str:
        cases = [c for c in cases if filter_str.lower() in c["id"].lower()]

    rows: list[dict] = []
    for case in cases:
        for arm, runner in (("A", lambda c: run_arm_a(c, legacy_dir)),
                            ("B", lambda c: run_arm_b(c, False)),
                            ("C", lambda c: run_arm_b(c, True))):
            result = runner(case)
            rows.append(_metrics(case, result, arm))

    by_arm = {a: [r for r in rows if r["arm"] == a] for a in "ABC"}
    per_arm_means = {
        a: {m: round(sum(r[m] for r in rs) / len(rs), 4)
            for m in PAIRED_METRICS}
        for a, rs in by_arm.items()
    }
    paired = {
        "B_minus_A": _paired(by_arm["A"], by_arm["B"]),
        "C_minus_B": _paired(by_arm["B"], by_arm["C"]),
    }
    source_id_validity = {
        a: round(sum(r["source_id_validity"] for r in by_arm[a]
                     if r["source_id_validity"] is not None)
                 / max(1, sum(1 for r in by_arm[a]
                              if r["source_id_validity"] is not None)), 4)
        for a in "BC"
    }

    report = {
        "meta": {
            "description": "final_answer refactor A/B — fully mocked "
                           "(scripted turns, stubbed tools, $0 spend)",
            "arms": {
                "A": "legacy router + legacy terminal protocol "
                     "(finish/final), pristine worktree at cd72bc9",
                "B": "current router + final_answer protocol "
                     "(source-ID selection)",
                "C": "classifier-first HYBRID — golden classifier decides "
                     "the first tool action, orchestrator plans the rest "
                     "with B's argument/terminal controller; NOT a full "
                     "classifier orchestrator",
            },
            "comparisons": {
                "B_minus_A": "isolates the final_answer refactor",
                "C_minus_B": "isolates the classifier-first effect",
            },
            "golden_cases": len(cases),
            "clusters": sorted({c["id"].split("-")[0] for c in cases}),
            "identical_conditions": ["queries", "scripted model behaviour",
                                     "tool stubs", "budgets (6 turns / 4 tools)",
                                     "answer-layer stub", "assertion engine"],
            "model_pins": "mocked — no LLM calls; real-model pins apply only "
                          "to the proposed real-LLM smoke test",
            "bootstrap": {"iters": BOOTSTRAP_ITERS, "seed": BOOTSTRAP_SEED,
                          "unit": "golden-id cluster (id prefix)"},
            "cost": "actual spend $0.00 (mocked); cost driver is llm_turns",
            "legacy_worktree": str(legacy_dir),
            "legacy_commit": LEGACY_BASELINE_COMMIT,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
        "per_arm_means": per_arm_means,
        "source_id_validity": source_id_validity,
        "paired": paired,
        "structural_notes": [
            "Under scripting, premature/missed finalization and source-ID "
            "errors are structural zeros — they become informative only "
            "with a real model (see the real-LLM smoke proposal).",
            "A delivers EVERYTHING collected on finish=true; B/C deliver "
            "only what final_answer selects — the unexpected-output metric "
            "is where the legacy leak shows up.",
            "C's first-action accuracy is 1.0 by construction (the golden "
            "classifier IS the expectation) — it measures structure, not "
            "classifier quality.",
            "Turn structure per tool case: A = n orchestrator turns; "
            "B = n+1 (explicit final_answer); C = n orchestrator + 1 "
            "classifier (total n+1, same as B).",
            "Arm A latency includes subprocess spawn (~0.5 s/case) — it "
            "is a harness artifact, NOT a protocol comparison; use "
            "llm_turns for the cost story.",
        ],
        "per_case": rows,
    }
    out_path.write_text(json.dumps(report, indent=2))

    print(f"A/B harness — {len(cases)} case(s) x 3 arms\n" + "=" * 64)
    for a in "ABC":
        m = per_arm_means[a]
        print(f"arm {a}: first-action {m['first_action_correct']:.2f} | "
              f"sequence {m['sequence_correct']:.2f} | args {m['argument_correct']:.2f} | "
              f"visible-ok {m['visible_ok']:.2f} | unexpected {m['unexpected_outputs']:.2f} | "
              f"coverage {m['evidence_coverage']:.2f} | llm_turns {m['llm_turns']:.2f}")
    for cmp_name, cmp_data in paired.items():
        print(f"\npaired {cmp_name} (cluster-bootstrap 95% CI):")
        for m, d in cmp_data.items():
            print(f"  {m:26s} {d['mean_diff']:+.3f}  [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    print(f"\nreport → {out_path}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default=None)
    ap.add_argument("--legacy-dir", type=Path, default=DEFAULT_LEGACY_DIR)
    ap.add_argument("--out", type=Path, default=EVALS_DIR / "ab_report.json")
    args = ap.parse_args()
    sys.exit(run(args.filter, args.legacy_dir, args.out))
