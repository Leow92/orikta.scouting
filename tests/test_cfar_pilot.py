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
        assert to.ADAPTER_VERSION == "tool-router-v0.2"
        assert to._PROMPT_FILE.name == "tool_router_v0.2.json"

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
# Adjudication counterexample regressions (reviews 3c01ea5 and        #
# fc39a3c4).  "A generic 'tests pass' claim is not evidence": every   #
# confirmed counterexample gets a test through the real audit        #
# pipeline, plus the rejected-dataset negative control.               #
# ------------------------------------------------------------------ #
import audit_datasets  # noqa: E402
import freeze_splits   # noqa: E402
import jev_client      # noqa: E402
import estimator_bakeoff  # noqa: E402
import run_exploration  # noqa: E402
import run_pilot       # noqa: E402
import json            # noqa: E402
from collections import Counter  # noqa: E402

_FIXTURES = Path(__file__).parent / "fixtures" / "cfar_rejected_round2"


def _audit(**sets):
    return audit_datasets.run(write_artifact=False, sets=sets)


def _has(report, kind, a_text=None, b_text=None):
    for f in report["findings"]:
        if f["kind"] != kind:
            continue
        if a_text is not None and f["a"] != a_text:
            continue
        if b_text is not None and f["b"] != b_text:
            continue
        return True
    return False


def _c(case, tool, cluster, players=None, **kw):
    c = {"case": case, "expected_tool": tool, "cluster": cluster,
         "stratum": "clear-cut", "language": "en", "boundary": None}
    if players:
        c["expected_args"] = {"players": players}
    c.update(kw)
    return c


_UNRELATED_HELD = _c("Save Haaland for later", "shortlist", "sl-add-h",
                    players=["Haaland"])


class TestAuditCounterexamples:
    """Round-1 contamination classes, reproduced with synthetic cases
    through the real audit pipeline."""

    def test_c22_h22_template_pair_across_splits(self):
        cal = _c("Qui est le meilleur entre Wirtz et Musiala ?",
                 "compare", "cp-h2h-c",
                 players=["Wirtz", "Musiala"], language="fr")
        held = _c("Qui est le meilleur entre Isak et Gordon ?",
                  "compare", "cp-h2h-h",
                  players=["Isak", "Gordon"], language="fr")
        r = _audit(calibration=[cal], heldout=[held])
        # slot normalization: both fold to 'qui est le meilleur entre P et P'
        assert audit_datasets.norm(
            cal["case"], ["Wirtz", "Musiala"]) == audit_datasets.norm(
            held["case"], ["Isak", "Gordon"])
        assert _has(r, "exact-template", cal["case"], held["case"])
        assert _has(r, "near-dup-cross-split", cal["case"], held["case"])

    def test_c25_h21_same_player_same_tool_across_splits(self):
        cal = _c("Should we be worried about Rice's form?", "analyze",
                 "an-form-c", players=["Rice"])
        held = _c("Is Rice still the same player?", "analyze",
                  "an-form-h", players=["Rice"])
        r = _audit(calibration=[cal], heldout=[held])
        assert _has(r, "same-player-intent", cal["case"], held["case"])

    def test_c26_h27_partial_player_overlap(self):
        # round 2: the full-tuple check missed ONE shared player
        cal = _c("Ekitiké ou Kalimuendo, qui inspire le plus confiance ?",
                 "compare", "cp-conf-c",
                 players=["Ekitiké", "Kalimuendo"], language="fr")
        held = _c("Who's the better signing today: Lacazette or "
                  "Kalimuendo?", "compare", "cp-conf-h",
                  players=["Lacazette", "Kalimuendo"])
        r = _audit(calibration=[cal], heldout=[held])
        assert _has(r, "same-player-intent", cal["case"], held["case"])

    def test_c22_dev22_reference_reuse(self):
        cal = _c("Qui est le meilleur entre Wirtz et Musiala ?",
                 "compare", "cp-h2h-c",
                 players=["Wirtz", "Musiala"], language="fr")
        dev = _c("Qui est le meilleur entre Bellingham et Rodrygo ?",
                 "compare", "ignored",
                 players=["Bellingham", "Rodrygo"], language="fr")
        r = _audit(calibration=[cal], heldout=[_UNRELATED_HELD], dev=[dev])
        assert _has(r, "near-dup-reference", cal["case"], dev["case"])

    def test_c41_h41_league_position_count_slot_swap(self):
        cal = _c("Top 5 goalkeepers in La Liga", "discover", "di-lb-c")
        held = _c("Top 10 wingers in the Bundesliga", "discover",
                  "di-lb-h")
        r = _audit(calibration=[cal], heldout=[held])
        assert _has(r, "near-dup-cross-split", cal["case"], held["case"])

    def test_shortlist_boilerplate_near_dup(self):
        cal = _c("Put Isak on my shortlist", "shortlist", "sl-add-c",
                 players=["Isak"])
        held = _c("Add Bellingham to my shortlist", "shortlist",
                  "sl-add-h", players=["Bellingham"])
        r = _audit(calibration=[cal], heldout=[held])
        assert _has(r, "near-dup-cross-split", cal["case"], held["case"])

    def test_prompt_template_variant_flagged(self):
        # the scorer prompt's discover criteria example, verbatim
        cal = _c("Find the best U21 left-backs in Ligue 1", "discover",
                 "di-lb-c")
        r = _audit(calibration=[cal], heldout=[_UNRELATED_HELD])
        assert _has(r, "prompt-template", cal["case"])

    def test_unrelated_pair_not_flagged_placeholder_guard(self):
        # regression for the audit's own round-1 bug: slot markers must
        # survive normalization.  Before the fix this unrelated pair
        # flagged at seq=0.67 because 'Lacazette' was deleted, not slotted.
        cal = _c("Le meilleur de Lacazette, est-ce passé ?", "trend",
                 "tr-dec-c", players=["Lacazette"], language="fr")
        dev = _c("Les meilleurs milieux de Ligue 1 pour un bloc bas",
                 "discover", "ignored", language="fr")
        r = _audit(calibration=[cal], heldout=[_UNRELATED_HELD], dev=[dev])
        assert r["findings"] == []

    def test_shingle_jaccard_primitives(self):
        a = audit_datasets.shingles("Put Isak on my shortlist")
        b = audit_datasets.shingles("Add Bellingham to my shortlist")
        assert "my shortlist" in a & b
        assert audit_datasets.jaccard(a, b) == pytest.approx(1 / 7)

    def test_review_devhard_reuse_documented_not_flagged(self):
        shared = "Compare the top two"
        dev_hard = [_c(shared, "compare", "ignored")]
        review = [{"case": shared, "language": "en",
                   "flags": {"missing_context": True}}]
        r = _audit(calibration=[_c("Full report on Haaland", "analyze",
                                   "an-rep-c", players=["Haaland"])],
                   heldout=[_UNRELATED_HELD],
                   dev_hard=dev_hard, review_missing_context=review)
        assert r["findings"] == []
        assert r["intentional_reuse_review_of_devhard"] == [shared]


class TestRound2Counterexamples:
    """Counterexamples confirmed by the fc39a3c4 adjudication."""

    def test_normalization_does_not_corrupt_real_vocabulary(self):
        # 'Rice' must not eat 'price' (H03), 'Son' must not eat
        # 'season' (C13), 'Raya' must not eat 'Rayan' (H13)
        n = audit_datasets.norm(
            "Should we move for Gordon before his price explodes?",
            ["Gordon"])
        assert n == "should we move for P before his price explodes"
        n = audit_datasets.norm(
            "What's changed in Rice's game since last season?", ["Rice"])
        assert n == "what s changed in P s game since last season"
        n = audit_datasets.norm("Analyser Rayan Cherki",
                                ["Raya", "Rayan Cherki"])
        assert n == "analyser P"
        n = audit_datasets.norm("Has Son's output dropped?", ["Son"])
        assert n == "has P s output dropped"

    def test_h04_h28_h37_reference_player_contamination(self):
        # same player + same tool vs dev/dev_hard blocks
        held = _c("Lautaro peut-il porter une attaque de Champions "
                  "League ?", "analyze", "an-lvl-h",
                  players=["Lautaro"], language="fr")
        dev_hard = [_c("Is Lautaro at Champions League level already?",
                       "analyze", "ignored", players=["Lautaro"])]
        r = _audit(calibration=[], heldout=[held], dev_hard=dev_hard)
        assert _has(r, "ref-player-overlap", held["case"])

        held2 = _c("Two names on the table: Isak and Osimhen. Pick.",
                   "compare", "cp-ch-h",
                   players=["Isak", "Osimhen"])
        dev = [_c("Osimhen or Gyokeres — who scores more?", "compare",
                  "ignored", players=["Osimhen", "Gyokeres"])]
        r2 = _audit(calibration=[], heldout=[held2], dev=dev)
        assert _has(r2, "ref-player-overlap", held2["case"])

    def test_mirrored_design_flagged_and_independent_design_passes(self):
        tools = (["analyze"] * 3 + ["trend"] * 3 + ["compare"] * 2 +
                 ["similar"] * 2)
        cal = [_c(f"Query number {i} about the game", t, f"cl-c{i}")
               for i, t in enumerate(tools)]
        # mirrored: same tool/stratum/language/boundary per row
        held_mirrored = [_c(f"Different wording number {i}", t,
                            f"cl-h{i}") for i, t in enumerate(tools)]
        r = _audit(calibration=cal, heldout=held_mirrored)
        assert _has(r, "mirrored-design")
        assert _has(r, "mirrored-design-tool")

        # independent: different row order breaks the alignment
        held_shuffled = list(reversed(held_mirrored))
        r2 = _audit(calibration=cal, heldout=held_shuffled)
        assert not _has(r2, "mirrored-design")
        assert not _has(r2, "mirrored-design-tool")

    def test_prompt_extractor_query_examples_only(self):
        tpls = audit_datasets.prompt_query_examples()
        # translation hints are NOT query examples (round-2 decision:
        # 'défenseurs centraux' as prompt-taught was REJECTED)
        assert not any("centraux" in t for t in tpls)
        # actual quoted query examples ARE extracted
        assert "find the best N S in L" in tpls
        assert "who plays like P" in tpls
        assert "clear my shortlist" in tpls
        assert "donne moi N1 meilleurs S de L" in tpls

    def test_within_split_near_dup_flagged(self):
        a = _c("Put Isak on my shortlist", "shortlist", "sl-add-c",
               players=["Isak"])
        b = _c("Add Isak to my shortlist", "shortlist", "sl-add-c2",
               players=["Isak"])
        r = _audit(calibration=[a, b], heldout=[_UNRELATED_HELD])
        assert _has(r, "near-dup-within-split")

    def test_cluster_checks(self):
        cal = _c("Analyze Mbappé", "analyze", "an-rep-c",
                 players=["Mbappé"])
        held_same = _c("Everything on Mbappé", "analyze", "an-rep-c",
                       players=["Mbappé"])
        r = _audit(calibration=[cal], heldout=[held_same])
        assert _has(r, "cluster-overlap")

        held_nocluster = dict(held_same)
        held_nocluster["case"] = "Everything on Haaland"
        held_nocluster["expected_args"] = {"players": ["Haaland"]}
        held_nocluster.pop("cluster")
        r2 = _audit(calibration=[cal], heldout=[held_nocluster])
        assert _has(r2, "cluster-missing")

    def test_negative_control_rejected_round2_datasets(self):
        """The adjudication's own evidence pattern: the audit must flag
        the rejected fc39a3c4 datasets it was rewritten to catch."""
        sets = {
            "calibration": json.loads(
                (_FIXTURES / "calibration.json").read_text()),
            "heldout": json.loads(
                (_FIXTURES / "heldout.json").read_text()),
            "review_missing_context": json.loads(
                (_FIXTURES / "review_missing_context.json").read_text()),
            "dev": json.loads(
                (audit_datasets._DATASETS / "dev.json").read_text()),
            "dev_hard": json.loads(
                (audit_datasets._DATASETS / "dev_hard.json").read_text()),
        }
        r = _audit(**sets)
        kinds = Counter(f["kind"] for f in r["findings"])
        # the confirmed counts from the adjudication
        assert kinds["same-player-intent"] == 8
        assert kinds["ref-player-overlap"] >= 3
        assert kinds["mirrored-design"] == 1
        assert kinds["mirrored-design-tool"] == 1
        m = r["mirroring"]
        assert m["observed_tuple_matches"] >= 50
        assert m["observed_tool_matches"] >= 55
        assert m["observed_tuple_matches"] > m["null_tuple_q99"]
        assert m["observed_tool_matches"] > m["null_tool_q99"]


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
        m = r["mirroring"]
        assert m["observed_tuple_matches"] <= m["null_tuple_q99"]
        assert m["observed_tool_matches"] <= m["null_tool_q99"]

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
            for c in cases:
                assert c["stratum"] and ("boundary" in c)
                assert c.get("cluster"), "cluster ID required"

    def test_clusters_disjoint_across_splits(self):
        cal = {c["cluster"] for c in self._load("calibration")}
        held = {c["cluster"] for c in self._load("heldout")}
        assert cal and held
        assert cal & held == set()

    def test_shortlist_operation_coverage(self):
        # round 2: held-out had zero clear cases — both splits must
        # cover the operation space with different distributions
        for name in ("calibration", "heldout"):
            ops = Counter(
                (c["expected_args"] or {}).get("operation")
                for c in self._load(name)
                if c["expected_tool"] == "shortlist")
            assert ops["add"] >= 3 and ops["view"] >= 3
            assert ops["clear"] >= 1, f"{name} lacks a clear case"

    def test_review_set_independent_flags(self):
        review = self._load("review_missing_context")
        assert len(review) == 12
        for c in review:
            assert set(c["flags"]) == {"missing_context", "chained",
                                       "two_way"}
            # independent booleans, not a mutually exclusive kind
        mc = [c for c in review if c["flags"]["missing_context"]]
        ch = [c for c in review if c["flags"]["chained"]]
        tw = [c for c in review if c["flags"]["two_way"]]
        assert len(mc) == 8 and len(ch) == 1 and len(tw) == 4
        # R05: chained, first tool discover
        r05 = next(c for c in review
                   if c["case"].startswith("Who's better: Doué"))
        assert r05["flags"]["chained"] and r05["first_tool"] == "discover"
        # R11: missing context, NOT chained (discover unreliable offline)
        r11 = next(c for c in review if c["case"] == "Compare the top two")
        assert r11["flags"]["missing_context"]
        assert not r11["flags"]["chained"]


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
        pt = m["per_tool"]["analyze"]
        assert pt["n_own"] == 2
        assert pt["correctness"] == pytest.approx(1 / 2)
        # round-2 blocker 2: per-tool JOINT correctness (k/n_own) + CI
        assert pt["joint_k"] == 1
        assert pt["joint_correctness"] == pytest.approx(1 / 2)
        assert pt["joint_ci95"][0] <= 0.5 <= pt["joint_ci95"][1]
        assert m["per_tool"]["trend"]["n_own"] == 1
        assert m["per_tool"]["trend"]["correctness"] == pytest.approx(1.0)
        assert m["per_tool"]["trend"]["joint_correctness"] == \
            pytest.approx(1.0)

    def test_per_tool_coverage_ci95(self):
        # round-3.1 backlog item 5: per-tool coverage carries a
        # Clopper-Pearson CI, not a bare proportion
        m = run_pilot._arm_metrics(
            "x", ["analyze"] * 3 + ["trend"] * 7,
            ["analyze", "analyze", "trend"] + ["trend"] * 7,
            abstain=[False, False, True] + [False] * 7)
        pt = m["per_tool"]["analyze"]
        assert pt["coverage"] == pytest.approx(2 / 3)
        assert pt["coverage_ci95"][0] <= 2 / 3 <= pt["coverage_ci95"][1]
        assert pt["coverage_ci95"][0] > 0.0
        assert pt["coverage_ci95"][1] < 1.0     # 2/3, not 0/1 or n/n
        full = m["per_tool"]["trend"]
        assert full["coverage"] == pytest.approx(1.0)
        assert full["coverage_ci95"][1] == pytest.approx(1.0)
        assert full["coverage_ci95"][0] < 1.0

    def test_paired_cluster_bootstrap_effect_size(self):
        # round-3.1 backlog item 5: paired effect sizes with CIs —
        # the same cluster resample carries both arms
        clusters = ["a", "a", "b", "b", "c", "c"]
        ok1 = [True, True, True, False, True, False]   # 4/6
        ok2 = [True, False, True, False, False, False]  # 2/6
        boot = run_pilot._paired_cluster_bootstrap(clusters, ok1, ok2)
        assert boot["n_clusters"] == 3
        assert boot["ci95"][0] <= boot["ci95"][1]
        # identical arms: difference exactly zero in every replicate
        same = run_pilot._paired_cluster_bootstrap(clusters, ok1, ok1)
        assert same["ci95"] == [0.0, 0.0]

    def test_joint_and_coverage_clopper_pearson_cis(self):
        m = run_pilot._arm_metrics(
            "x", ["analyze"] * 8 + ["trend"] * 2,
            ["analyze"] * 8 + ["trend"] * 2)
        assert m["joint_correctness"] == pytest.approx(1.0)
        assert m["joint_correctness_ci95"][1] == 1.0
        assert m["joint_correctness_ci95"][0] > 0.5
        # full coverage: coverage CI == joint CI (same k, n)
        assert m["coverage_ci95"] == m["joint_correctness_ci95"]
        # with abstention the two CIs separate
        m2 = run_pilot._arm_metrics(
            "x", ["analyze", "trend", "analyze"],
            ["analyze", "trend", "analyze"], abstain=[False, True, False])
        assert m2["coverage"] == pytest.approx(2 / 3)
        assert m2["coverage_ci95"][0] <= 2 / 3 <= m2["coverage_ci95"][1]
        assert m2["joint_correctness_ci95"][0] <= 2 / 3 \
            <= m2["joint_correctness_ci95"][1]
        assert m2["accepted_precision_ci95"][0] <= 1.0 \
            <= m2["accepted_precision_ci95"][1]

    def test_boundary_report_uses_boundary_metadata(self):
        # round-2 blocker 1: denominators come from case boundary
        # METADATA, not expected-tool membership; pair confusions are
        # separate from other wrong predictions.
        cases = [
            {"case": "q1", "expected_tool": "analyze",
             "boundary": "analyze-trend", "cluster": "c1"},
            {"case": "q2", "expected_tool": "trend",
             "boundary": "trend-analyze", "cluster": "c2"},
            {"case": "q3", "expected_tool": "analyze",
             "boundary": None, "cluster": "c3"},
            {"case": "q4", "expected_tool": "analyze",
             "boundary": "analyze-trend", "cluster": "c4"},
        ]
        preds = ["trend", "compare", "analyze", "analyze"]
        abstain = [False, False, False, True]
        r = run_pilot._boundary_report(cases, preds, abstain)
        bt = r["analyze<->trend"]
        assert bt["n_cases"] == 3            # q1, q2, q4 carry metadata
        assert bt["n_accepted"] == 2        # q4 abstained
        assert bt["n_pair_confusions"] == 1  # q1: analyze → trend
        assert bt["n_other_wrong"] == 1      # q2: trend → compare
        assert bt["errors"][0]["error_class"] == "pair-confusion"
        assert bt["errors"][1]["error_class"] == "other-wrong"
        # q3 has no boundary metadata → never counted in any pair
        assert r["analyze<->compare"]["n_cases"] == 0
        assert all("q3" not in e["case"]
                   for v in r.values() for e in v["errors"])

    def test_mcnemar_exact_known_values(self):
        # b=1, c=9: two-sided exact p = 2·P(X≤1), X~Bin(10, 0.5)
        assert run_pilot._mcnemar_exact(1, 9) == pytest.approx(22 / 1024)
        assert run_pilot._mcnemar_exact(0, 0) == 1.0   # no discordance
        assert run_pilot._mcnemar_exact(5, 5) == 1.0   # symmetric → cap

    def test_holm_bonferroni(self):
        adj = run_pilot._holm([0.01, 0.04, 0.03])
        assert adj == pytest.approx([0.03, 0.06, 0.06])
        # order-preserving and monotone under ties
        assert run_pilot._holm([0.10, 0.10]) == pytest.approx([0.20, 0.20])

    def test_cluster_bootstrap_resamples_clusters(self):
        # round-2 decision: within-split clusters break i.i.d. — the
        # CI comes from resampling CLUSTERS, effective n = cluster count
        clusters = ["a", "a", "b", "b", "c"]
        outcomes = [True, True, True, False, True]
        cb = run_pilot._cluster_bootstrap(clusters, outcomes,
                                          n_boot=500, seed=20241222)
        assert cb["n_clusters"] == 3
        assert cb["effective_sample_size"] == 3
        assert 0.0 <= cb["ci95"][0] <= 0.8 <= cb["ci95"][1] <= 1.0
        # deterministic under the seed
        cb2 = run_pilot._cluster_bootstrap(clusters, outcomes,
                                           n_boot=500, seed=20241222)
        assert cb2 == cb

    def test_cache_misses_counts_unique_uncached(self, tmp_path,
                                                 monkeypatch):
        # round-2 blocker 3: live calls are PREDICTED from a cache
        # snapshot before scoring starts
        (tmp_path / "a.json").write_text("{}")
        monkeypatch.setattr(run_pilot, "_cache_path",
                            lambda q: tmp_path / f"{q}.json")
        assert run_pilot._cache_misses(["a", "a", "b", "b", "c"]) == 2

    def test_validation_postconditions_are_hard_requirements(self):
        from types import SimpleNamespace

        ok = SimpleNamespace(contaminated=False, identity_checked=True,
                             unverified_routes=[])
        run_pilot._check_validation_postconditions(ok)   # no raise
        with pytest.raises(SystemExit, match="contamination"):
            run_pilot._check_validation_postconditions(
                SimpleNamespace(contaminated=None, identity_checked=True,
                                unverified_routes=[]))
        with pytest.raises(SystemExit, match="identity"):
            run_pilot._check_validation_postconditions(
                SimpleNamespace(contaminated=False,
                                identity_checked=False,
                                unverified_routes=[]))
        with pytest.raises(SystemExit, match="unverified"):
            run_pilot._check_validation_postconditions(
                SimpleNamespace(contaminated=False, identity_checked=True,
                                unverified_routes=["similar"]))

    def test_latency_groups_separated(self):
        lat = run_pilot._latency_summary(1.0, [0.01, 0.02, 0.03, 0.04],
                                         [0.1, 0.2, 0.3, 0.4])
        assert set(lat) == {"jev_cold_live_per_query",
                            "jev_warm_cache_total",
                            "jev_warm_per_query_p50",
                            "jev_warm_per_query_p95",
                            "jev_warm_per_query_p99",
                            "router_p50", "router_p95", "router_p99"}
        assert lat["jev_cold_live_per_query"] == 1.0
        assert lat["jev_warm_cache_total"] == pytest.approx(0.1)
        assert lat["jev_warm_per_query_p50"] == pytest.approx(0.03)
        assert lat["jev_warm_per_query_p95"] == pytest.approx(0.04)
        assert lat["jev_warm_per_query_p99"] == pytest.approx(0.04)
        assert lat["router_p50"] == pytest.approx(0.3)
        assert lat["router_p95"] == pytest.approx(0.4)
        assert run_pilot._pct([], 0.5) != run_pilot._pct([], 0.5)  # nan


class TestFreezeProtocol:
    """Blocker 3 + round-2 freeze governance: verification covers every
    frozen artifact INCLUDING the owner approval, and the pilot cannot
    freeze itself — proven end-to-end against throwaway artifacts,
    never the real ones."""

    def test_refuses_without_manifest(self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_pilot, "_ARTIFACTS", tmp_path)
        with pytest.raises(SystemExit, match="no freeze manifest"):
            run_pilot._verify_freeze()

    def test_manifest_schema_agreement_and_tamper_detection(
            self, tmp_path, monkeypatch):
        manifest = freeze_splits.build_manifest()
        assert "adjudication_sha256" in manifest
        assert "analysis_plan_sha256" in manifest   # round-2 blocker
        # round-3.1 backlog item 6: review set + audit/runner code
        # are frozen too
        assert "review_set_sha256" in manifest
        assert "audit_code_sha256" in manifest
        assert "runner_code_sha256" in manifest
        # simulate the owner approval + what freeze_splits.main()
        # augments: the approval references the CURRENT adjudication
        # doc, and the manifest pins the approval artifact itself
        approval = {"approved_by": "owner",
                    "adjudication_sha256": manifest["adjudication_sha256"]}
        (tmp_path / "owner_approval.json").write_text(
            json.dumps(approval))
        manifest["owner_approval_sha256"] = freeze_splits._sha(
            tmp_path / "owner_approval.json")[:16]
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
        # a swapped approval artifact must hard-stop scoring too
        manifest["calibration_sha256"] = freeze_splits.build_manifest()[
            "calibration_sha256"]
        (tmp_path / "owner_approval.json").write_text(
            json.dumps({**approval, "approved_by": "attacker"}))
        (tmp_path / "freeze_manifest.json").write_text(
            json.dumps(manifest))
        with pytest.raises(SystemExit, match="freeze violated"):
            run_pilot._verify_freeze()

    def test_cache_attestation_both_roots(self, tmp_path):
        """Round-3.1 backlog item 6: freeze refuses if ANY held-out
        query has a cache entry in EITHER root, under any known
        (adapter, prompt) identity."""
        import hashlib
        from tool_options import JEV_MODEL
        heldout = [{"case": "Held-out probe query?"}]
        roots = {"cache": tmp_path / "cache",
                 "cache_exploration": tmp_path / "cache_exploration"}
        for r in roots.values():
            r.mkdir(parents=True)
        # clean: attestation passes and reports zero
        att = freeze_splits._assert_heldout_caches_clean(
            heldout=heldout, roots=roots)
        assert att["heldout_entries_found"] == 0
        assert att["checked_roots"] == ["cache", "cache_exploration"]
        # plant a held-out entry under the historical v0.1 identity
        key = hashlib.sha256(
            f"{JEV_MODEL}|tool-router-v0.1|fa85a77704456dee|"
            "Held-out probe query?".encode()).hexdigest()
        (roots["cache_exploration"] / f"{key}.json").write_text("{}")
        with pytest.raises(SystemExit, match="held-out"):
            freeze_splits._assert_heldout_caches_clean(
                heldout=heldout, roots=roots)
        # same entry in the confirmatory root also refuses
        (roots["cache_exploration"] / f"{key}.json").unlink()
        (roots["cache"] / f"{key}.json").write_text("{}")
        with pytest.raises(SystemExit, match="held-out"):
            freeze_splits._assert_heldout_caches_clean(
                heldout=heldout, roots=roots)

    def test_freeze_refuses_resubmission_status_and_self_freeze(
            self, tmp_path, monkeypatch):
        """Round-2 blocker: freeze is refused while the package is a
        resubmission awaiting adjudication, and cannot proceed without
        an owner-approval artifact matching the CURRENT adjudication
        doc."""
        adjudication_p = freeze_splits._HERE / "ADJUDICATION.md"

        # the current package IS a resubmission — main() must refuse
        # before running anything
        assert "resubmission" in \
            freeze_splits._adjudication_status(adjudication_p)
        with pytest.raises(SystemExit, match="resubmission"):
            freeze_splits.main()

        # no approval artifact → refuse
        monkeypatch.setattr(freeze_splits, "_ARTIFACTS", tmp_path)
        with pytest.raises(SystemExit, match="owner approval"):
            freeze_splits._require_owner_approval(adjudication_p)

        # an approval referencing a DIFFERENT adjudication doc is stale
        approval = {"approved_by": "owner", "adjudication_sha256": "0" * 16}
        (tmp_path / "owner_approval.json").write_text(
            json.dumps(approval))
        with pytest.raises(SystemExit, match="stale"):
            freeze_splits._require_owner_approval(adjudication_p)

        # a matching approval passes the gate
        approval["adjudication_sha256"] = freeze_splits._sha(
            adjudication_p)[:16]
        (tmp_path / "owner_approval.json").write_text(
            json.dumps(approval))
        assert freeze_splits._require_owner_approval(
            adjudication_p) == approval


class TestExplorationEnforcement:
    """Owner requirements before pass 1: the exploration track must
    be mechanically enforceable — 198-query allowlist with the review
    duplicates excluded, a separate cache root, held-out guards, a
    persistent ledger with a pre-attempt cap stop, and pass
    authorization beyond pass 1."""

    def test_allowlist_198_excludes_review_duplicates(self):
        cases = run_exploration._load_allowlist()
        assert len(cases) == 198
        assert Counter(s for s, _ in cases) == \
            Counter({"calibration": 60, "dev": 60, "dev_hard": 78})
        texts = {c["case"] for _, c in cases}
        held, rev = run_exploration._heldout_review_queries()
        assert texts & held == set()
        assert texts & rev == set()

    def test_exploration_cache_root_is_separate(self):
        q = "Who plays like Bellingham?"
        exp_p = run_exploration._exp_cache_path(q)
        assert exp_p.parent == run_exploration._EXP_CACHE
        assert run_exploration._EXP_CACHE != jev_client._CACHE_DIR
        assert exp_p != jev_client._cache_path(q)

    def test_heldout_guard_trips_on_cached_heldout_query(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_exploration, "_EXP_CACHE", tmp_path)
        held, _ = run_exploration._heldout_review_queries()
        p = run_exploration._exp_cache_path(sorted(held)[0])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        with pytest.raises(SystemExit, match="held-out"):
            run_exploration._assert_heldout_clean(
                [run_exploration.prompt_hash()], scan_log=False)

    def test_attempt_log_scan_trips_on_review_query(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_exploration, "_EXP_DIR", tmp_path)
        _, rev = run_exploration._heldout_review_queries()
        tmp_path.mkdir(exist_ok=True)
        (tmp_path / "attempts.jsonl").write_text(
            json.dumps({"query": sorted(rev)[0], "outcome": "ok"}) + "\n")
        with pytest.raises(SystemExit, match="review-set"):
            run_exploration._assert_heldout_clean([], scan_log=True)

    def test_pre_attempt_cap_stop(self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_exploration, "_EXP_DIR", tmp_path)
        state = run_exploration._new_ledger()
        state["passes"]["1"] = {"cap_attempts": 1, "attempts": 1}
        state["attempts_total"] = 1
        with pytest.raises(SystemExit, match="cap reached"):
            run_exploration._reserve_attempt(state, "1")

    def test_track_ceiling_and_checkpoint_stop(self, tmp_path,
                                               monkeypatch):
        monkeypatch.setattr(run_exploration, "_EXP_DIR", tmp_path)
        state = run_exploration._new_ledger()
        state["passes"]["9"] = {"cap_attempts": 9999, "attempts": 0}
        state["attempts_total"] = state["track_cap_attempts"]
        with pytest.raises(SystemExit, match="track ceiling"):
            run_exploration._reserve_attempt(state, "9")
        state["attempts_total"] = state["checkpoint_at"]
        with pytest.raises(SystemExit, match="checkpoint"):
            run_exploration._reserve_attempt(state, "9")

    def test_ledger_persists_across_processes(self, tmp_path,
                                              monkeypatch):
        monkeypatch.setattr(run_exploration, "_EXP_DIR", tmp_path)
        state = run_exploration._new_ledger()
        state["attempts_total"] = 7
        run_exploration._save_ledger(state)
        assert run_exploration._load_ledger()["attempts_total"] == 7

    def test_pass_beyond_1_requires_owner_authorization(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_exploration, "_EXP_DIR", tmp_path)
        assert run_exploration._authorize_pass(1)["cap_attempts"] == 250
        with pytest.raises(SystemExit, match="authorization"):
            run_exploration._authorize_pass(2, "psha", "snapsha")
        valid = {"pass": 2, "approved_by": "owner",
                 "cap_attempts": 300, "retry_allowance": 2,
                 "prompt_sha256_16": "psha",
                 "snapshot_sha256_16": "snapsha",
                 "pricing": {"usd_per_1k_input_tokens": 0.001,
                             "usd_per_1k_output_tokens": 0.002},
                 "usd_ceiling": 5.0}
        (tmp_path / "pass_authorization.json").write_text(
            json.dumps(valid))
        auth = run_exploration._authorize_pass(2, "psha", "snapsha")
        assert auth["cap_attempts"] == 300
        # every owner-required field is individually enforced
        for field in ("retry_allowance", "usd_ceiling", "pricing",
                      "prompt_sha256_16", "snapshot_sha256_16"):
            bad = dict(valid)
            bad.pop(field)
            (tmp_path / "pass_authorization.json").write_text(
                json.dumps(bad))
            with pytest.raises(SystemExit):
                run_exploration._authorize_pass(2, "psha", "snapsha")
        # a stale prompt/snapshot binding refuses
        (tmp_path / "pass_authorization.json").write_text(
            json.dumps(valid))
        with pytest.raises(SystemExit, match="prompt"):
            run_exploration._authorize_pass(2, "other", "snapsha")
        with pytest.raises(SystemExit, match="snapshot"):
            run_exploration._authorize_pass(2, "psha", "other")

    def test_usd_ceiling_stops_before_next_attempt(self, tmp_path,
                                                    monkeypatch):
        monkeypatch.setattr(run_exploration, "_EXP_DIR", tmp_path)
        state = run_exploration._new_ledger()
        state["passes"]["2"] = {"cap_attempts": 250, "attempts": 5,
                                "usd_ceiling": 1.0, "usd_spent": 1.0}
        with pytest.raises(SystemExit, match="USD ceiling"):
            run_exploration._reserve_attempt(state, "2")

    def test_retry_allowance_zero_is_single_attempt(self, tmp_path,
                                                    monkeypatch):
        monkeypatch.setattr(run_exploration, "_EXP_DIR", tmp_path)
        state = run_exploration._new_ledger()
        state["passes"]["2"] = {
            "cap_attempts": 250, "attempts": 0, "retry_allowance": 0,
            "pricing": {"usd_per_1k_input_tokens": 1.0,
                        "usd_per_1k_output_tokens": 1.0},
            "usd_ceiling": 100.0, "usd_spent": 0.0}

        def _boom(*a, **k):
            raise run_exploration.requests.RequestException("down")
        monkeypatch.setattr(run_exploration.requests, "post", _boom)
        monkeypatch.setattr(run_exploration.time, "sleep",
                            lambda s: None)
        with pytest.raises(JevError, match="after 1 attempts"):
            run_exploration._exp_post("q", "key", state, "2",
                                      "psha", "snapsha")
        assert state["passes"]["2"]["attempts"] == 1

    def test_snapshot_only_mode_writes_snapshot_zero_calls(
            self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(run_exploration, "_EXP_DIR", tmp_path)
        monkeypatch.setattr(run_exploration.sys, "argv",
                            ["run_exploration", "--snapshot-only"])
        monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
        run_exploration.main()      # must NOT require the API key
        out = capsys.readouterr().out
        assert "prompt_sha256_16" in out
        assert "snapshot_sha256_16" in out
        assert len(list((tmp_path / "snapshots").glob("*.json"))) == 1

    def test_crashed_pass_resumes_only_same_prompt_and_snapshot(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_exploration, "_EXP_DIR", tmp_path)
        state = run_exploration._new_ledger()
        psha = run_exploration.prompt_hash()
        state["passes"]["1"] = {"cap_attempts": 250, "attempts": 10,
                                "prompt_sha": psha,
                                "snapshot_sha": "snap1",
                                "status": "running"}
        assert run_exploration._resolve_pass(
            state, psha, "snap1") == ("1", state["passes"]["1"])
        with pytest.raises(SystemExit, match="prompt changed"):
            run_exploration._resolve_pass(state, "deadbeef0000ffff",
                                          "snap1")
        with pytest.raises(SystemExit, match="snapshot changed"):
            run_exploration._resolve_pass(state, psha, "snap2")

    def test_parse_exp_validates_like_the_client(self):
        probs, in_tok, out_tok = run_exploration._parse_exp(_payload())
        assert set(probs) == set(TOOLS)
        assert in_tok == 120 and out_tok == 12
        with pytest.raises(JevError, match="model mismatch"):
            run_exploration._parse_exp(_payload(model="jev-latest"))
        with pytest.raises(JevError, match="probabilities"):
            run_exploration._parse_exp(
                {"model": JEV_MODEL,
                 "answers": {"tool": {"type": "choice"}}})

    def test_snapshot_pins_all_inputs(self):
        h = run_exploration._snapshot_hashes()
        assert set(h) == {
            "EXPLORATION_PROTOCOL.md", "PASS2_ANALYSIS_PLAN.md",
            "datasets/calibration.json",
            "datasets/dev.json", "datasets/dev_hard.json",
            "run_exploration.py", "jev_client.py", "tool_options.py",
            "cfar_version"}
        assert all(len(v) == 16 for k, v in h.items()
                   if k != "cfar_version")

    def test_refuses_without_api_key(self, monkeypatch):
        # the accidental pass-1 start came from verifying this live with
        # `env -u` — load_dotenv() re-injected the key from .env.  The
        # no-key path is a TEST, never a live command.
        monkeypatch.setenv("TYPESAFE_API_KEY", "")
        with pytest.raises(SystemExit, match="TYPESAFE_API_KEY"):
            run_exploration.main()

    def test_route_spread_flags_constant_h0(self):
        # E1 finding from pass 1: saturated scores make a route's H0
        # a point mass — the spread report must surface it
        def dist(**over):
            d = {t: 0.0 for t in TOOLS}
            d.update(over)
            return d

        cal = [{"case": "q1", "expected_tool": "analyze"},
               {"case": "q2", "expected_tool": "analyze"},
               {"case": "q3", "expected_tool": "compare"}]
        by_query = {"q1": dist(analyze=0.9, compare=0.0),
                    "q2": dist(analyze=0.8, compare=0.0),
                    "q3": dist(analyze=0.1, compare=0.9)}
        spread = run_exploration._route_spread(cal, by_query)
        assert spread["compare"]["h0_constant"] is True
        assert spread["compare"]["h0_distinct"] == 1
        assert spread["compare"]["h1_min"] == pytest.approx(0.9)
        assert spread["analyze"]["h1_min"] == pytest.approx(0.8)


class TestEstimatorBakeoff:
    """Owner item 1 (2026-12-23): the nonparametric fallback must
    report finite-sample uncertainty, never a manufactured 0.05
    threshold.  50 H0 cases cannot certify 0.05 at 95% confidence
    even with zero observed activations."""

    def test_cp_bound_at_zero_exceedances(self):
        b50 = estimator_bakeoff._cp_upper_bound(0, 50)
        assert b50 == pytest.approx(0.0582, abs=1e-3)
        assert b50 > 0.05          # the owner's statistical catch
        assert estimator_bakeoff._cp_upper_bound(
            0, 450) == pytest.approx(0.00665, abs=1e-4)

    def test_min_n_certifying_target(self):
        n = estimator_bakeoff._min_n_for_target()
        assert n == 59
        assert estimator_bakeoff._cp_upper_bound(0, n) <= 0.05
        assert estimator_bakeoff._cp_upper_bound(0, n - 1) > 0.05

    def test_max_exceedances_certified_at_n450(self):
        k = estimator_bakeoff._max_exceedances_certified(450)
        assert k >= 10            # tranche-2 headroom
        assert estimator_bakeoff._cp_upper_bound(k, 450) <= 0.05
        assert estimator_bakeoff._cp_upper_bound(k + 1, 450) > 0.05

    def test_nonparam_route_constant_h0(self):
        res = estimator_bakeoff._nonparam_route([0.0] * 50,
                                                [0.99] * 10)
        assert res["perfectly_separated"] is True
        assert res["zero_exceedance_threshold"] == 0.0
        assert res["observed_pfa_at_zero_exceedance"] == 0.0
        assert res["h1_recall_at_zero_exceedance"] == 1.0
        assert res["certifies_target"] is False
        assert res["cp95_upper_bound"] == pytest.approx(0.0582,
                                                        abs=1e-3)

    def test_nonparam_route_spread_h0_still_not_certifiable(self):
        # even a perfectly separated route with spread H0 cannot
        # certify 0.05 at n=50 — separation is not certification
        h0 = [i / 200 for i in range(50)]
        res = estimator_bakeoff._nonparam_route(h0, [0.9] * 10)
        assert res["perfectly_separated"] is True
        assert res["certifies_target"] is False

    def test_nonparam_route_rejects_empty_inputs(self):
        with pytest.raises(ValueError):
            estimator_bakeoff._nonparam_route([], [0.9])
