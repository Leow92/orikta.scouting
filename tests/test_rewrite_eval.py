# tests/test_rewrite_eval.py
#
# Offline tests for the rewrite-fidelity eval: normalization, scoring,
# summarization, and one mocked end-to-end model pass.

import json

from evals import run_rewrite_eval as ev


CASE = {
    "id": "fr_ref_002",
    "category": "referent",
    "language": "fr",
    "conversation": [
        {"role": "user", "content": "Analyse Haaland"},
        {"role": "assistant", "content": "Haaland est un finisseur élite. Profils similaires : Isak et Mateta."},
    ],
    "followup": "compare le avec Isak",
    "expected": "compare Haaland avec Isak",
    "names": ["Haaland", "Isak"],
    "needs_rewrite": True,
}


# ------------------------------------------------------------------ #
# normalize                                                           #
# ------------------------------------------------------------------ #
class TestNormalize:
    def test_whitespace_and_french_spacing(self):
        assert ev.normalize("compare Haaland  avec Isak ?") == \
            ev.normalize("compare Haaland avec Isak?")

    def test_case_and_final_punctuation(self):
        assert ev.normalize("Analyse M. Godo.") == ev.normalize("analyse M. Godo")

    def test_quotes_stripped(self):
        assert ev.normalize('"analyse M. Godo"') == ev.normalize("analyse M. Godo")


# ------------------------------------------------------------------ #
# score_case                                                          #
# ------------------------------------------------------------------ #
class TestScoreCase:
    def test_exact_json_hit(self):
        raw = '{"has_references": true, "standalone_question": "compare Haaland avec Isak"}'
        s = ev.score_case(CASE, raw)
        assert s["exact"] and s["names_resolved"] and s["json_contract"]
        assert not s["error"]

    def test_name_form_violation_fails_names_check(self):
        # Correct referent, but the model invented an initial — the exact
        # match fails AND the names check flags the expansion.
        raw = '{"has_references": true, "standalone_question": "compare A. Haaland avec Isak"}'
        s = ev.score_case(CASE, raw)
        assert not s["exact"]
        assert not s["names_resolved"]

    def test_canonical_initial_name_passes(self):
        assert ev._names_resolved("analyse R. Cherki", ["R. Cherki"])
        assert not ev._names_resolved("analyse A. Cherki", ["R. Cherki"])
        assert not ev._names_resolved("analyse A. R. Cherki", ["R. Cherki"])

    def test_unresolved_reference_fails(self):
        raw = '{"has_references": true, "standalone_question": "compare le avec Isak"}'
        s = ev.score_case(CASE, raw)
        assert not s["exact"]
        assert not s["names_resolved"]      # "Haaland" missing

    def test_plain_text_fallback_still_scores(self):
        s = ev.score_case(CASE, "compare Haaland avec Isak")
        assert s["exact"] and not s["json_contract"]

    def test_api_error_marker_flagged(self):
        s = ev.score_case(CASE, "⚠️ Mistral request failed: boom")
        assert s["error"] and not s["exact"]

    def test_empty_names_list_passes(self):
        case = dict(CASE, names=[])
        s = ev.score_case(case, "whatever answer")
        assert s["names_resolved"]


# ------------------------------------------------------------------ #
# summarize                                                           #
# ------------------------------------------------------------------ #
class TestSummarize:
    def test_rates_and_categories(self):
        results = [
            {"category": "referent", "exact": True, "names_resolved": True,
             "json_contract": True, "error": False},
            {"category": "referent", "exact": False, "names_resolved": True,
             "json_contract": True, "error": False},
            {"category": "ellipsis", "exact": True, "names_resolved": False,
             "json_contract": False, "error": False},
        ]
        s = ev.summarize(results)
        assert s["n"] == 3
        assert abs(s["exact_rate"] - 2 / 3) < 1e-9
        assert abs(s["names_rate"] - 2 / 3) < 1e-9
        assert abs(s["json_contract_rate"] - 2 / 3) < 1e-9
        assert s["errors"] == 0
        assert s["by_category"]["referent"] == {"n": 2, "exact": 1, "names": 2}

    def test_empty_results(self):
        s = ev.summarize([])
        assert s["n"] == 0 and s["exact_rate"] == 0.0


# ------------------------------------------------------------------ #
# run_model (mocked LLM)                                              #
# ------------------------------------------------------------------ #
class TestRunModel:
    def test_end_to_end_mocked(self, monkeypatch):
        def fake_llm_chat(prompt, language, model, temperature,
                          kind="narrative", json_mode=False):
            assert json_mode is True
            assert temperature == 0
            assert kind == "rewriter"
            assert model == "ministral-8b-latest"
            assert "Haaland" in prompt            # conversation reached prompt
            assert "compare le avec Isak" in prompt
            return ('{"has_references": true, '
                    '"standalone_question": "compare Haaland avec Isak"}')

        monkeypatch.setattr("utils.llm_client.llm_chat", fake_llm_chat)
        results = ev.run_model("ministral-8b-latest", [CASE])
        assert len(results) == 1
        assert results[0]["exact"]
        assert results[0]["latency_ms"] >= 0

    def test_load_cases_shape(self):
        cases = ev.load_cases()
        assert len(cases) == 45
        required = {"id", "category", "language", "conversation",
                    "followup", "expected", "names", "needs_rewrite"}
        assert all(required <= set(c) for c in cases)
        # French-heavy mix — French is the documented risk area
        assert sum(c["language"] == "fr" for c in cases) == 28
        # every needs_rewrite case with names must expect them verbatim
        for c in cases:
            if c["needs_rewrite"] and c["names"]:
                assert all(n in c["expected"] for n in c["names"])
