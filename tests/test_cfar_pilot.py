# tests/test_cfar_pilot.py
#
# Unit tests for the cfar pilot's Jev adapter — response validation,
# model pinning, cache keying.  All offline: payloads are mocked, no
# network, no API key.

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evals" / "cfar_pilot"))

from jev_client import (  # noqa: E402
    JevError, _cache_path, _parse_response, _validate_probs,
)
from tool_options import CRITERIA, JEV_MODEL, TOOLS, prompt_hash  # noqa: E402


def _probs(**over):
    base = {t: 1.0 / len(TOOLS) for t in TOOLS}
    base.update(over)
    s = sum(base.values())
    return {t: v / s for t, v in base.items()}


def _payload(model=JEV_MODEL, probs=None):
    return {
        "model": model,
        "answers": {"tool": {"type": "choice", "choice": "analyze",
                             "confidence": 0.9,
                             "probabilities": probs or _probs()}},
        "usage": {"input_tokens": 120, "output_tokens": 12},
    }


class TestModelPin:
    def test_pinned_model_accepted(self):
        out = _parse_response(_payload())
        assert set(out) == set(TOOLS)

    def test_wrong_model_is_hard_error(self):
        with pytest.raises(JevError, match="model mismatch"):
            _parse_response(_payload(model="jev-latest"))

    def test_missing_model_is_error(self):
        with pytest.raises(JevError):
            _parse_response({"answers": {}})


class TestProbValidation:
    def test_valid_distribution_passes(self):
        p = _validate_probs(_probs())
        assert abs(sum(p.values()) - 1.0) < 1e-9

    def test_option_set_mismatch_rejected(self):
        bad = _probs()
        bad.pop("trend")
        with pytest.raises(JevError, match="option set"):
            _validate_probs(bad)

    def test_out_of_range_rejected(self):
        bad = _probs()
        bad["analyze"] = 1.5          # no renormalization — trips range check
        with pytest.raises(JevError, match="outside \\[0,1\\]"):
            _validate_probs(bad)

    def test_non_finite_rejected(self):
        bad = _probs()
        bad["analyze"] = float("nan")
        with pytest.raises(JevError):
            _validate_probs(bad)

    def test_bad_sum_rejected(self):
        bad = {t: 0.05 for t in TOOLS}          # sums to 0.30
        with pytest.raises(JevError, match="sum"):
            _validate_probs(bad)


class TestResponseShape:
    def test_missing_tool_question_rejected(self):
        p = {"model": JEV_MODEL, "answers": {"other": {}}}
        with pytest.raises(JevError, match="answers.tool"):
            _parse_response(p)

    def test_missing_probabilities_rejected(self):
        p = {"model": JEV_MODEL,
              "answers": {"tool": {"type": "choice", "choice": "analyze"}}}
        with pytest.raises(JevError, match="probabilities"):
            _parse_response(p)


class TestCacheKey:
    def test_key_is_deterministic_and_query_sensitive(self):
        a = _cache_path("Who plays like Bellingham?")
        b = _cache_path("Who plays like Bellingham?")
        c = _cache_path("Who plays like Pedri?")
        assert a == b
        assert a != c

    def test_key_lives_in_pilot_cache_dir(self):
        p = _cache_path("x")
        assert p.parent.name == "cache"
        assert "cfar_pilot" in str(p)


class TestPromptFreeze:
    def test_prompt_loads_from_canonical_file(self):
        import tool_options as to
        assert to.ADAPTER_VERSION == "tool-router-v0.1"
        assert to._PROMPT_FILE.name == "tool_router_v0.1.json"

    def test_criteria_cover_exactly_the_six_tools(self):
        assert set(CRITERIA) == set(TOOLS)

    def test_prompt_hash_is_stable_and_file_sensitive(self):
        import tool_options as to
        h = prompt_hash()
        assert h == prompt_hash()
        assert len(h) == 16
        # the hash covers the file bytes — a whitespace edit changes it
        original = to._PROMPT_FILE.read_bytes()
        try:
            to._PROMPT_FILE.write_bytes(original + b"\n")
            assert prompt_hash() != h
        finally:
            to._PROMPT_FILE.write_bytes(original)
        assert prompt_hash() == h


# ------------------------------------------------------------------ #
# Adjudication counterexample regressions (review 3c01ea5).            #
# "A generic 'tests pass' claim is not evidence": each blocking       #
# finding and code blocker gets a test that reproduces it.            #
# ------------------------------------------------------------------ #
import audit_datasets  # noqa: E402
import freeze_splits   # noqa: E402
import run_pilot       # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402


def _audit(**sets):
    return audit_datasets.run(write_artifact=False, sets=sets)


def _has(report, kind, a_text, b_text=None):
    for f in report["findings"]:
        if (f["kind"] == kind and f["a"] == a_text
                and (b_text is None or f["b"] == b_text)):
            return True
    return False


_UNRELATED_HELD = {"case": "Save Haaland for later",
                   "expected_tool": "shortlist",
                   "expected_args": {"operation": "add",
                                     "players": ["Haaland"],
                                     "list_name": "default"}}


class TestAuditCounterexamples:
    """Each test reproduces one contamination class from the REJECT
    adjudication with synthetic cases, through the real audit pipeline."""

    def test_c22_h22_template_pair_across_splits(self):
        cal = {"case": "Qui est le meilleur entre Wirtz et Musiala ?",
               "expected_tool": "compare",
               "expected_args": {"players": ["Wirtz", "Musiala"]}}
        held = {"case": "Qui est le meilleur entre Isak et Gordon ?",
                "expected_tool": "compare",
                "expected_args": {"players": ["Isak", "Gordon"]}}
        r = _audit(calibration=[cal], heldout=[held])
        # slot normalization: both fold to 'qui est le meilleur entre P et P'
        assert audit_datasets.norm(
            cal["case"], ["Wirtz", "Musiala"]) == audit_datasets.norm(
            held["case"], ["Isak", "Gordon"])
        assert _has(r, "exact-template", cal["case"], held["case"])
        assert _has(r, "near-dup-cross-split", cal["case"], held["case"])

    def test_c25_h21_same_player_same_tool_across_splits(self):
        cal = {"case": "Should we be worried about Rice's form?",
               "expected_tool": "analyze",
               "expected_args": {"players": ["Rice"]}}
        held = {"case": "Is Rice still the same player?",
                "expected_tool": "analyze",
                "expected_args": {"players": ["Rice"]}}
        r = _audit(calibration=[cal], heldout=[held])
        assert _has(r, "same-player-intent", cal["case"], held["case"])

    def test_c22_dev22_reference_reuse(self):
        cal = {"case": "Qui est le meilleur entre Wirtz et Musiala ?",
               "expected_tool": "compare",
               "expected_args": {"players": ["Wirtz", "Musiala"]}}
        dev = {"case": "Qui est le meilleur entre Bellingham et Rodrygo ?",
               "expected_tool": "compare",
               "expected_args": {"players": ["Bellingham", "Rodrygo"]}}
        r = _audit(calibration=[cal], heldout=[_UNRELATED_HELD], dev=[dev])
        assert _has(r, "near-dup-reference", cal["case"], dev["case"])

    def test_c41_h41_league_position_count_slot_swap(self):
        cal = {"case": "Top 5 goalkeepers in La Liga",
               "expected_tool": "discover", "expected_args": {}}
        held = {"case": "Top 10 wingers in the Bundesliga",
                "expected_tool": "discover", "expected_args": {}}
        r = _audit(calibration=[cal], heldout=[held])
        assert _has(r, "near-dup-cross-split", cal["case"], held["case"])

    def test_shortlist_boilerplate_near_dup(self):
        cal = {"case": "Put Isak on my shortlist",
               "expected_tool": "shortlist",
               "expected_args": {"operation": "add", "players": ["Isak"],
                                  "list_name": "default"}}
        held = {"case": "Add Bellingham to my shortlist",
                "expected_tool": "shortlist",
                "expected_args": {"operation": "add",
                                  "players": ["Bellingham"],
                                  "list_name": "default"}}
        r = _audit(calibration=[cal], heldout=[held])
        assert _has(r, "near-dup-cross-split", cal["case"], held["case"])

    def test_prompt_template_variant_flagged(self):
        # the scorer prompt's discover criteria example, verbatim
        cal = {"case": "Find the best U21 left-backs in Ligue 1",
               "expected_tool": "discover", "expected_args": {}}
        r = _audit(calibration=[cal], heldout=[_UNRELATED_HELD])
        assert _has(r, "prompt-template", cal["case"])

    def test_unrelated_pair_not_flagged_placeholder_guard(self):
        # regression for the audit's own bug: slot markers must survive
        # normalization.  Before the fix this unrelated pair flagged at
        # seq=0.67 because 'Lacazette' was deleted, not slotted.
        cal = {"case": "Le meilleur de Lacazette, est-ce passé ?",
               "expected_tool": "trend",
               "expected_args": {"players": ["Lacazette"]}}
        dev = {"case": "Les meilleurs milieux de Ligue 1 pour un bloc bas",
               "expected_tool": "discover", "expected_args": {}}
        r = _audit(calibration=[cal], heldout=[_UNRELATED_HELD], dev=[dev])
        assert r["findings"] == []

    def test_shingle_jaccard_primitives(self):
        a = audit_datasets.shingles("Put Isak on my shortlist")
        b = audit_datasets.shingles("Add Bellingham to my shortlist")
        assert "my shortlist" in a & b
        assert audit_datasets.jaccard(a, b) == pytest.approx(1 / 7)

    def test_review_devhard_reuse_documented_not_flagged(self):
        shared = "Compare the top two"
        dev_hard = [{"case": shared, "expected_tool": "compare",
                     "expected_args": {}}]
        review = [{"kind": "chained", "case": shared, "language": "en"}]
        r = _audit(calibration=[{"case": "Full report on Haaland",
                                 "expected_tool": "analyze",
                                 "expected_args": {"players": ["Haaland"]}}],
                   heldout=[_UNRELATED_HELD],
                   dev_hard=dev_hard, review_missing_context=review)
        assert r["findings"] == []
        assert r["intentional_reuse_review_of_devhard"] == [shared]


class TestRealDatasets:
    """The resubmission's headline claims, checked against the actual
    files every time the suite runs."""

    def _load(self, name):
        return json.loads(
            (audit_datasets._DATASETS / f"{name}.json").read_text())

    def test_audit_clean_on_real_datasets(self):
        r = audit_datasets.run(write_artifact=False)
        assert r["findings"] == []
        assert len(r["intentional_reuse_review_of_devhard"]) == 12

    def test_split_invariants(self):
        for name in ("calibration", "heldout"):
            cases = self._load(name)
            assert len(cases) == 60
            assert Counter(c["expected_tool"] for c in cases) == \
                Counter({t: 10 for t in TOOLS})
            assert Counter(c["language"] for c in cases) == \
                Counter({"en": 30, "fr": 30})
            assert Counter(c["stratum"] for c in cases) == \
                Counter({"clear-cut": 24, "near-boundary": 18,
                         "implicit": 12, "adversarial": 6})
            for c in cases:  # blocker 4: every case has both fields
                assert c["stratum"] and ("boundary" in c)

    def test_review_set_kind_counts(self):
        review = self._load("review_missing_context")
        assert len(review) == 12
        assert Counter(c["kind"] for c in review) == \
            Counter({"missing_context": 8, "two_way": 3, "chained": 1})


class TestRunPilotMetrics:
    """Code blockers 4–7: the metric layer must not be able to hide
    per-tool results, out-of-vocabulary predictions, or boundary pairs."""

    def test_confusion_matrix_has_other_column(self):
        m = run_pilot._arm_metrics(
            "x", ["analyze", "trend", "analyze"],
            ["analyze", "trend", "small_talk"])
        assert "other" in m["confusion_matrix"]["analyze"]
        assert m["confusion_matrix"]["analyze"]["other"] == 1
        assert m["confusion_matrix"]["analyze"]["analyze"] == 1
        assert m["joint_correctness"] == pytest.approx(2 / 3)
        assert m["top1_accuracy"] == pytest.approx(2 / 3)

    def test_abstention_excluded_from_confusion_and_precision(self):
        m = run_pilot._arm_metrics(
            "x", ["analyze", "trend", "analyze"],
            ["analyze", "trend", "analyze"], abstain=[False, True, False])
        assert m["coverage"] == pytest.approx(2 / 3)
        assert m["accepted_precision"] == pytest.approx(1.0)
        assert m["joint_correctness"] == pytest.approx(2 / 3)
        assert "top1_accuracy" not in m
        assert sum(sum(row.values())
                   for row in m["confusion_matrix"].values()) == 2

    def test_per_tool_reported_separately(self):
        m = run_pilot._arm_metrics(
            "x", ["analyze", "analyze", "trend"],
            ["analyze", "trend", "trend"])
        assert m["per_tool"]["analyze"]["n_own"] == 2
        assert m["per_tool"]["analyze"]["correctness"] == \
            pytest.approx(1 / 2)
        assert m["per_tool"]["trend"]["n_own"] == 1
        assert m["per_tool"]["trend"]["correctness"] == pytest.approx(1.0)

    def test_boundary_report_per_pair_denominators(self):
        cases = [{"case": "a"}, {"case": "b"}, {"case": "c"}]
        r = run_pilot._boundary_report(
            ["trend", "trend", "discover"],
            ["analyze", "trend", "discover"],
            [False, False, False], cases)
        assert set(r) == {f"{a}<->{b}"
                          for a, b in run_pilot.BOUNDARY_PAIRS}
        at = r["analyze<->trend"]
        assert at["n_cases"] == 2 and at["n_errors"] == 1
        assert at["errors"][0]["expected"] == "trend"
        # a pair with no cases still reports its denominator (blocker 7)
        assert r["analyze<->compare"]["n_cases"] == 0
        assert r["similar<->discover"]["n_cases"] == 1

    def test_latency_groups_separated(self):
        lat = run_pilot._latency_summary(1.0, 2.0,
                                         [0.1, 0.2, 0.3, 0.4])
        assert set(lat) == {"jev_cold_live_per_query",
                            "jev_warm_cache_total",
                            "router_p50", "router_p95", "router_p99"}
        assert lat["jev_cold_live_per_query"] == 1.0
        assert lat["jev_warm_cache_total"] == 2.0
        assert lat["router_p50"] == pytest.approx(0.3)
        assert lat["router_p95"] == pytest.approx(0.4)
        assert run_pilot._pct([], 0.5) != run_pilot._pct([], 0.5)  # nan


class TestFreezeProtocol:
    """Blocker 3: freeze verification covers every frozen artifact —
    proven end-to-end against a throwaway manifest, never the real one."""

    def test_refuses_without_manifest(self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_pilot, "_ARTIFACTS", tmp_path)
        with pytest.raises(SystemExit, match="no freeze manifest"):
            run_pilot._verify_freeze()

    def test_manifest_schema_agreement_and_tamper_detection(
            self, tmp_path, monkeypatch):
        manifest = freeze_splits.build_manifest()
        assert "adjudication_sha256" in manifest
        tmp_path.mkdir(exist_ok=True)
        (tmp_path / "freeze_manifest.json").write_text(
            json.dumps(manifest))
        monkeypatch.setattr(run_pilot, "_ARTIFACTS", tmp_path)
        assert run_pilot._verify_freeze() == manifest
        # a tampered dataset hash must hard-stop scoring
        manifest["calibration_sha256"] = "0" * 64
        (tmp_path / "freeze_manifest.json").write_text(
            json.dumps(manifest))
        with pytest.raises(SystemExit, match="freeze violated"):
            run_pilot._verify_freeze()
