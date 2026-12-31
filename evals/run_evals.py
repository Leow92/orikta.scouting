#!/usr/bin/env python3
# evals/run_evals.py
#
# Agent eval suite: runs golden queries against the REAL orchestrator LLM
# with stubbed tools (no API-football, no narrative cost).  This isolates
# the routing/planning intelligence — the layer that regresses when prompts
# or models change.
#
# Usage:
#   python evals/run_evals.py                # full suite
#   python evals/run_evals.py --filter chain  # subset by id substring
#
# Requires MISTRAL_API_KEY (orchestrator calls are real).  ~1-2 min, ~$0.01.

from __future__ import annotations
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

EVALS_DIR = Path(__file__).parent
GOLDEN = EVALS_DIR / "golden_queries.json"

# repo root on sys.path so `agents`, `tools`, `utils` import cleanly
sys.path.insert(0, str(EVALS_DIR.parent))

from tools.similar import _resolve_similar_leagues

# ---------------------------------------------------------------------------
# Deterministic tool stubs — realistic enough for the orchestrator to plan
# over (names to extract from observations), with markers to check which
# outputs survive into the final answer.
# ---------------------------------------------------------------------------
STUB_OUTPUTS = {
    "analyze": (
        "### Deep Analysis\n\n**R. Duval** is an elite profile: "
        "Goals per 90 — 99p, Assists per 90 — 96p.\n\n"
        "<!--STUB_OUTPUT_ANALYZE-->"
    ),
    "compare": (
        "### 🆚 Head-to-Head\n\nR. Duval vs the other player.\n\n"
        "<!--STUB_OUTPUT_COMPARE-->"
    ),
    "grade": (
        "### 🧮 Grade — R. Duval · ST/CF\n\n"
        "**84.2/100 [A-]** — Starter\n\n"
        "_2 400 mins · Ligue 1 (95%) · confidence 84%_\n\n"
        "| Position | Score/100 | Top drivers |\n|---|---:|---|\n"
        "| **ST/CF** | **84.2** | Goals per 90 (w=0.26), Shot Accuracy % (w=0.16) |\n"
        "| Winger | 78.9 | Dribble Success % (w=0.20) |\n\n"
        "<!--STUB_OUTPUT_GRADE-->"
    ),
    "similar": (
        "### 🔍 Similar Players\n\n"
        "| # | Player | Club | Similarity |\n|---|---|---|---|\n"
        "| 1 | **R. Duval** | Olympique Rivois | 91.2/100 |\n"
        "| 2 | M. Ferrand | FC Valmont | 85.0/100 |\n\n"
        "<!--STUB_OUTPUT_SIMILAR-->"
    ),
    "discover": (
        "### 🌟 Discovery — Best players\n\n"
        "| # | Player | Club | Position | Age | Grade |\n|---|---|---|---|---:|---:|\n"
        "| 1 | **A. Topplayer** | Test FC | Attacker | 22 | 71.3/100 |\n"
        "| 2 | B. Second | Test FC | Attacker | 24 | 68.0/100 |\n"
        "| 3 | C. Third | Test FC | Attacker | 25 | 65.1/100 |\n\n"
        "<!--STUB_OUTPUT_DISCOVER-->"
    ),
    "trend": (
        "### 📈 Trend — R. Duval (2023–24 → 2025–26)\n\n"
        "| Metric | 2023–24 | 2024–25 | 2025–26 | Δ |\n"
        "|---|---:|---:|---:|---:|\n"
        "| Goals per 90 | 0.40 | 0.55 | 0.68 | **↑ +0.28** |\n"
        "| Assists per 90 | 0.15 | 0.30 | 0.32 | **↑ +0.17** |\n"
        "| Minutes played | 1 200 | 2 100 | 2 600 | +1 400 |\n\n"
        "📈 **On the rise** — Goals per 90 up (0.40 → 0.68); "
        "minutes rising (1 200 → 2 600).\n\n"
        "<!--STUB_OUTPUT_TREND-->"
    ),
    "market_value": (
        "### 💰 Market Values\n\n"
        "| Player | Market value | Club |\n|---|---|---|\n"
        "| **R. Duval** | €40M (Transfermarkt, 12/2026) | Olympique Rivois |\n"
        "| **M. Ferrand** | €25M (Transfermarkt, 12/2026) | FC Valmont |\n"
        "| **K. Sorel** | €15M (Transfermarkt, 12/2026) | AS Cornouaille |\n\n"
        "<!--STUB_OUTPUT_MARKET_VALUE-->"
    ),
}


def _shortlist_stub_output(op: str, players: list) -> str:
    """Operation-aware shortlist stub.  The view stub returns fixed saved
    names so memory-dependent chains (view → analyze) can plan over them."""
    if op == "add":
        names = ", ".join(f"**{p}**" for p in players) or "nothing"
        return (
            f"✅ Saved to **default**: {names}.\n\n"
            f"**default** now holds {max(len(players), 3)} player(s): "
            "R. Duval, M. Ferrand, K. Sorel.\n\n"
            "<!--STUB_OUTPUT_SHORTLIST-->"
        )
    if op == "clear":
        return "🗑️ Shortlist **default** cleared.\n\n<!--STUB_OUTPUT_SHORTLIST-->"
    return (
        "📌 Shortlist **default** (3 player(s)): "
        "**R. Duval**, **M. Ferrand**, **K. Sorel**.\n\n"
        "<!--STUB_OUTPUT_SHORTLIST-->"
    )
MARKERS = {
    "analyze": "<!--STUB_OUTPUT_ANALYZE-->",
    "compare": "<!--STUB_OUTPUT_COMPARE-->",
    "grade": "<!--STUB_OUTPUT_GRADE-->",
    "similar": "<!--STUB_OUTPUT_SIMILAR-->",
    "discover": "<!--STUB_OUTPUT_DISCOVER-->",
    "shortlist": "<!--STUB_OUTPUT_SHORTLIST-->",
    "trend": "<!--STUB_OUTPUT_TREND-->",
    "market_value": "<!--STUB_OUTPUT_MARKET_VALUE-->",
}


def _make_recorder(calls: list):
    def make_stub(action: str):
        def stub(*args, **kwargs):
            calls.append({"action": action, "args": list(args), "kwargs": kwargs})
            if action == "discover":
                return _discover_stub_output(args[0] if args else {})
            if action == "shortlist":
                return _shortlist_stub_output(args[0] if args else "view",
                                               kwargs.get("players") or [])
            return STUB_OUTPUTS[action]
        return stub
    return make_stub


def _discover_stub_output(criteria: dict) -> str:
    """Criteria-aware discover stub: the observation must plausibly match the
    request, or the orchestrator (correctly) refuses to chain on bad data."""
    pos = str(criteria.get("position") or "player")
    league = str(criteria.get("league") or "the league")
    club = criteria.get("club")
    scope = f"at {club}" if club else f"in {league}"
    group = "Defender" if "back" in pos or "defend" in pos else (
        "Goalkeeper" if "keep" in pos or "gardien" in pos else (
        "Midfielder" if "midfield" in pos or "milieu" in pos else "Attacker"))
    return (
        f"### 🌟 Discovery — Best {pos}s {scope}\n\n"
        f"| # | Player | Club | Position | Age | Grade |\n"
        f"|---|---|---|---|---:|---:|\n"
        f"| 1 | **R. Duval** | Olympique Rivois | {group} | 20 | 71.3/100 |\n"
        f"| 2 | M. Ferrand | FC Valmont | {group} | 21 | 68.0/100 |\n"
        f"| 3 | K. Sorel | AS Cornouaille | {group} | 22 | 65.1/100 |\n\n"
        "<!--STUB_OUTPUT_DISCOVER-->"
    )


# ---------------------------------------------------------------------------
# Assertion engine
# ---------------------------------------------------------------------------
def _check_case(case: dict, calls: list, response: str, language: str,
                terminals: list | None = None) -> list[str]:
    """Return a list of failure reasons (empty = pass)."""
    failures = []
    expect = case["expect"]
    actual_actions = [c["action"] for c in calls]

    # 1. tool sequence
    exp_actions = expect.get("actions")
    if exp_actions is not None and actual_actions != exp_actions:
        failures.append(f"actions: expected {exp_actions}, got {actual_actions}")

    # 2. language
    exp_lang = expect.get("language")
    if exp_lang is not None:
        actual = "fr" if language == "Français" else "en"
        if actual != exp_lang:
            failures.append(f"language: expected {exp_lang}, got {actual}")

    # 3. visible outputs — final_answer selection semantics: the expected
    #    markers must be present IN ORDER, and no other marker may leak
    #    into the deliverable (an unselected output staying visible is a
    #    protocol violation, not a style issue)
    exp_visible = expect.get("visible")
    if exp_visible is not None:
        found = sorted(
            (response.find(m), a) for a, m in MARKERS.items() if m in response
        )
        actual_order = [a for _, a in found]
        missing = [a for a in exp_visible if MARKERS[a] not in response]
        unexpected = [a for a in actual_order if a not in exp_visible]
        if missing:
            failures.append(f"output missing from final answer: {missing}")
        if unexpected:
            failures.append(f"unexpected outputs in final answer: {unexpected}")
        if not missing and not unexpected and actual_order != exp_visible:
            failures.append(
                f"visible outputs out of order: expected {exp_visible}, "
                f"got {actual_order}")

    # 4. no tool calls for guardrail cases
    if expect.get("no_tools") and calls:
        failures.append(f"expected no tool calls, got {actual_actions}")

    # 3b. terminal action — recorded by wrapping _validate_source_ids,
    #     which the router calls exactly once per final_answer attempt.
    #     Distinguishes "final_answer, no tools" (conversational) from
    #     blocked / out_of_scope (also toolless, but wrong for identity
    #     and guidance queries).
    exp_terminal = expect.get("terminal")
    if exp_terminal is not None:
        got_terminals = list(terminals or [])
        if got_terminals != [exp_terminal]:
            failures.append(
                f"terminal: expected [{exp_terminal!r}], got {got_terminals}")

    # 5. call args
    for action, spec in expect.get("calls", {}).items():
        action_calls = [c for c in calls if c["action"] == action]
        if not action_calls:
            failures.append(f"expected a {action} call, none happened")
            continue
        call = action_calls[0]

        if "players" in spec:
            # shortlist passes players as a kwarg, other tools positionally
            got = (call["kwargs"].get("players") or []) if action == "shortlist" \
                else (call["args"][0] if call["args"] else [])
            wanted = spec["players"]
            if len(got) != len(wanted):
                failures.append(f"{action} players: expected {len(wanted)} names, got {got}")
            for want in wanted:
                # intent matching, not string form: "Mbappe" matches
                # "Kylian Mbappe" (the agent may expand to full names)
                if not any(want.lower() in g.lower() or g.lower() in want.lower()
                           for g in got):
                    failures.append(f"{action} players: {want!r} not matched in {got}")

        # league scope (similar tool): intent-matched through the resolver —
        # "Big 5", "5 grands championnats", "transfer market" all mean the
        # same five league ids
        if "league" in spec:
            got_ids, _ = _resolve_similar_leagues(call["kwargs"].get("league"))
            want_ids, _ = _resolve_similar_leagues(spec["league"])
            if got_ids != want_ids:
                failures.append(
                    f"{action} league: expected {spec['league']!r} ({want_ids}), "
                    f"got {call['kwargs'].get('league')!r} ({got_ids})")

        # role override (grade tool): intent-matched through the role
        # normalizer — "dm", "defensive midfielder" all mean ("mf", "dm")
        if "role" in spec:
            from tools.grading import _normalize_role
            got_role = call["kwargs"].get("role")
            want_role = spec["role"]
            if _normalize_role(str(got_role or "")) != _normalize_role(str(want_role or "")):
                failures.append(
                    f"{action} role: expected {want_role!r}, "
                    f"got {got_role!r}")

        if "operation" in spec:
            got_op = call["args"][0] if call["args"] else call["kwargs"].get("operation")
            if got_op != spec["operation"]:
                failures.append(f"{action} operation: expected {spec['operation']!r}, got {got_op!r}")

        if "criteria" in spec:
            got = call["args"][0] if call["args"] else {}
            if not isinstance(got, dict):
                failures.append(f"{action} criteria: expected dict, got {type(got).__name__}")
                continue
            for key, want in spec["criteria"].items():
                if key.endswith("_contains"):
                    real_key = key[: -len("_contains")]
                    got_val = str(got.get(real_key) or "")
                    if want.lower() not in got_val.lower():
                        failures.append(f"{action} criteria.{real_key}: '{want}' not in '{got_val}'")
                else:
                    if got.get(key) != want:
                        failures.append(f"{action} criteria.{key}: expected {want!r}, got {got.get(key)!r}")

    return failures


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run(filter_str: str | None = None) -> int:
    # Isolate shortlist storage: the tool is stubbed so the real DB is never
    # touched, but pin the path anyway so a stub gap can't touch real data.
    os.environ["ORIKTA_SHORTLIST_DB"] = str(Path(tempfile.mkdtemp()) / "eval_shortlists.db")

    cases = json.loads(GOLDEN.read_text())
    if filter_str:
        cases = [c for c in cases if filter_str.lower() in c["id"].lower()]

    print(f"Agent eval suite — {len(cases)} case(s)\n" + "=" * 60)

    def _run_case(case: dict) -> tuple[list[str], float]:
        calls: list = []
        terminals: list = []
        stubber = _make_recorder(calls)
        from agents.router import _validate_source_ids as _orig_validate_source_ids

        def _terminal_recorder(ids, available):
            terminals.append("final_answer")
            return _orig_validate_source_ids(ids, available)

        t0 = time.time()
        try:
            # The answer layer (post-loop narrative synthesis) is stubbed out:
            # evals isolate routing/planning intelligence; synthesis is
            # unit-tested in tests/test_router.py (TestAnswerSynthesis).
            with patch("agents.router._synthesize_answer", return_value=""), \
                 patch("agents.router.analyze_player", side_effect=stubber("analyze")), \
                 patch("agents.router.compare_players", side_effect=stubber("compare")), \
                 patch("agents.router.grade_players", side_effect=stubber("grade")), \
                 patch("agents.router.similar_players", side_effect=stubber("similar")), \
                patch("agents.router.discover_players", side_effect=stubber("discover")), \
                patch("agents.router.shortlist", side_effect=stubber("shortlist")), \
                patch("agents.router.trend_players", side_effect=stubber("trend")), \
                patch("agents.router.market_value_report", side_effect=stubber("market_value")), \
                patch("agents.router._validate_source_ids", side_effect=_terminal_recorder):
                from agents.router import route_query
                response, language = route_query(case["query"])
            failures = _check_case(case, calls, response, language, terminals)
        except Exception as e:
            failures = [f"EXCEPTION: {str(e)[:120]}"]
        return failures, time.time() - t0

    results = []
    for case in cases:
        failures, dt = _run_case(case)
        flaky = False
        if failures:
            # one retry: transient API hiccups ≠ routing regressions
            failures, dt2 = _run_case(case)
            dt += dt2
            flaky = not failures

        status = "PASS" if not failures else "FAIL"
        results.append((case["id"], status, failures, dt, flaky))
        label = f"{case['id']:38s} {dt:5.1f}s" + ("  (flaky)" if flaky else "")
        print(f"[{status}] {label}")
        for f in failures:
            print(f"       ↳ {f}")

    passed = sum(1 for r in results if r[1] == "PASS")
    flaky_count = sum(1 for r in results if r[4])
    total = len(results)
    total_time = sum(r[3] for r in results)
    print("=" * 60)
    print(f"{passed}/{total} passed • {flaky_count} flaky • {total_time:.0f}s total")
    return 0 if passed == total else 1


if __name__ == "__main__":
    filter_str = None
    if len(sys.argv) > 2 and sys.argv[1] == "--filter":
        filter_str = sys.argv[2]
    sys.exit(run(filter_str))
