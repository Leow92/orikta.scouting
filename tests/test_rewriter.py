# tests/test_rewriter.py
#
# The rewriter resolves follow-up references into standalone questions.
# Contract: no history → no LLM call; any failure → the original query.

import pytest

from utils import rewriter
from utils.rewriter import (
    rewrite_followup,
    _conversation_block,
    _guess_language,
)

HISTORY = [
    {"role": "user", "content": "Who plays like Bellingham?"},
    {
        "role": "assistant",
        "content": (
            "R. Cherki is the closest profile to Bellingham in Ligue 1 [1], "
            "followed by M. Godo and A. Richardson. [2]\n\n---\n\n"
            "## Source 1 — similar\n(table)"
        ),
    },
]


# ------------------------------------------------------------------ #
# rewrite_followup                                                    #
# ------------------------------------------------------------------ #
class TestRewriteFollowup:
    def test_no_history_returns_original_without_llm(self, monkeypatch):
        calls = []
        monkeypatch.setattr(rewriter, "llm_chat",
                            lambda *a, **k: calls.append(1) or "x")
        assert rewrite_followup("analyze Pedri", []) == "analyze Pedri"
        assert rewrite_followup("analyze Pedri", None) == "analyze Pedri"
        assert calls == []

    def test_success_resolves_reference(self, monkeypatch):
        def fake(prompt, language, model, temperature, kind="narrative",
                json_mode=False):
            assert model == rewriter.REWRITER_MODEL
            assert temperature == 0
            assert kind == "rewriter"             # telemetry label
            assert json_mode is True              # JSON contract requested
            assert "R. Cherki" in prompt          # context reached the prompt
            assert "analyze the first one" in prompt
            return ('{"has_references": true, "standalone_question": '
                    '"analyze R. Cherki and compare R. Cherki with Pedri"}')

        monkeypatch.setattr(rewriter, "llm_chat", fake)
        out = rewrite_followup("analyze the first one and compare him with Pedri", HISTORY)
        assert out == "analyze R. Cherki and compare R. Cherki with Pedri"

    def test_llm_error_marker_returns_original(self, monkeypatch):
        monkeypatch.setattr(rewriter, "llm_chat",
                            lambda *a, **k: "⚠️ Mistral request failed: boom")
        q = "analyze the first one"
        assert rewrite_followup(q, HISTORY) == q

    def test_exception_returns_original(self, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("api down")
        monkeypatch.setattr(rewriter, "llm_chat", boom)
        q = "analyze him"
        assert rewrite_followup(q, HISTORY) == q

    def test_empty_output_returns_original(self, monkeypatch):
        monkeypatch.setattr(rewriter, "llm_chat", lambda *a, **k: "   ")
        q = "analyze him"
        assert rewrite_followup(q, HISTORY) == q

    def test_surrounding_quotes_stripped(self, monkeypatch):
        monkeypatch.setattr(
            rewriter, "llm_chat",
            lambda *a, **k: '{"has_references": true, "standalone_question": '
                            '"analyze R. Cherki"}')
        assert rewrite_followup("analyze him", HISTORY) == "analyze R. Cherki"

    def test_standalone_returned_unchanged(self, monkeypatch):
        monkeypatch.setattr(
            rewriter, "llm_chat",
            lambda *a, **k: '{"has_references": false, '
                            '"standalone_question": "How good is Pedri?"}')
        assert rewrite_followup("How good is Pedri?", HISTORY) == "How good is Pedri?"

    def test_fenced_json_parsed(self, monkeypatch):
        monkeypatch.setattr(
            rewriter, "llm_chat",
            lambda *a, **k: '```json\n{"has_references": true, '
                            '"standalone_question": "analyze R. Cherki"}\n```')
        assert rewrite_followup("analyze him", HISTORY) == "analyze R. Cherki"

    def test_plain_text_fallback_still_used(self, monkeypatch):
        # Contract violation, but a usable question — v0.3 behavior kept so
        # the rewrite is never lost to a formatting slip.
        monkeypatch.setattr(rewriter, "llm_chat",
                            lambda *a, **k: "analyze R. Cherki")
        assert rewrite_followup("analyze him", HISTORY) == "analyze R. Cherki"

    def test_brace_garbage_returns_original(self, monkeypatch):
        monkeypatch.setattr(rewriter, "llm_chat",
                            lambda *a, **k: '{"has_references": tru')
        q = "analyze him"
        assert rewrite_followup(q, HISTORY) == q

    def test_json_without_question_returns_original(self, monkeypatch):
        monkeypatch.setattr(rewriter, "llm_chat",
                            lambda *a, **k: '{"has_references": true}')
        q = "analyze him"
        assert rewrite_followup(q, HISTORY) == q

    def test_model_env_override(self, monkeypatch):
        monkeypatch.setenv("MISTRAL_REWRITER_MODEL", "ministral-8b-latest")
        monkeypatch.setattr(rewriter, "llm_chat", lambda *a, **k: "x")
        import importlib
        import utils.rewriter as mod
        importlib.reload(mod)
        try:
            assert mod.REWRITER_MODEL == "ministral-8b-latest"
        finally:
            importlib.reload(rewriter)


# ------------------------------------------------------------------ #
# Conversation block                                                  #
# ------------------------------------------------------------------ #
class TestConversationBlock:
    def test_roles_and_citation_markers(self):
        block = _conversation_block(HISTORY)
        assert block.startswith("User: Who plays like Bellingham?")
        assert "Assistant: R. Cherki is the closest" in block
        assert "[1]" not in block and "[2]" not in block

    def test_long_assistant_content_truncated(self):
        long_msg = {"role": "assistant", "content": "A. First is great. " + "x" * 2000}
        block = _conversation_block([long_msg])
        line = block.split("\n\n")[0]
        assert len(line) <= rewriter._ASSISTANT_CAP + len("Assistant: ") + 5
        assert line.startswith("Assistant: A. First is great.")
        assert " … " in line                     # head AND tail kept —
        assert line.endswith("xxx")              # follow-up offers live at the end

    def test_user_content_not_truncated(self):
        long_msg = {"role": "user", "content": "y" * 2000}
        block = _conversation_block([long_msg])
        assert len(block) > 2000

    def test_history_capped_to_last_turns(self):
        history = [{"role": "user", "content": f"q{i}"} for i in range(10)]
        block = _conversation_block(history)
        assert "q0" not in block
        assert "q9" in block
        assert block.count("User:") == rewriter._HISTORY_TURNS


# ------------------------------------------------------------------ #
# Language guess                                                      #
# ------------------------------------------------------------------ #
class TestGuessLanguage:
    @pytest.mark.parametrize("text", [
        "Qui sont les 10 meilleurs buteurs des 5 grands championnats ?",
        "Compare Mbappé et Yamal",
        "analyse le deuxième",
        "sur Schick stp",                    # offer-answer fragment (prod regression)
        "ok merci",
    ])
    def test_french(self, text):
        assert _guess_language(text) == "Français"

    @pytest.mark.parametrize("text", [
        "Who are the top scorers in the Big 5?",
        "analyze the first one and compare him with Pedri",
        "trend Wahi",
        "what about Schick?",                # 'sur' must not match inside words
    ])
    def test_english(self, text):
        assert _guess_language(text) == "English"
