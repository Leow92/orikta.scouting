# tests/test_router.py
#
# Unit tests for the agentic orchestrator in agents/router.py.
# _llm_turn is mocked with scripted turn sequences so no real API calls
# are made; the tools (analyze_player, compare_players, similar_players,
# discover_players) are mocked to isolate the loop mechanics.

from __future__ import annotations
import pytest
from unittest.mock import patch, MagicMock, call

from agents.router import (
    MAX_TURNS,
    MAX_TOOL_CALLS,
    SEPARATOR,
    _assemble_final,
    _sanitize_observation,
)


@pytest.fixture(autouse=True)
def _no_answer_synthesis():
    """Loop-mechanics tests run with the answer layer stubbed out — the
    synthesis LLM has its own dedicated tests in TestAnswerSynthesis."""
    with patch("agents.router._synthesize_answer", return_value=""):
        yield


# ---------------------------------------------------------------------------
# Helpers — scripted orchestrator turns
# ---------------------------------------------------------------------------

def _turn(action: str, args: dict | None = None, finish: bool = True,
          message: str = "", language: str = "en", thought: str = "") -> dict:
    return {
        "thought": thought, "action": action, "args": args,
        "finish": finish, "message": message, "language": language,
    }


def _analyze_turn(name: str, finish: bool = True, language: str = "en") -> dict:
    return _turn("analyze", {"players": [name]}, finish=finish, language=language)


def _compare_turn(a: str, b: str, finish: bool = True, language: str = "en") -> dict:
    return _turn("compare", {"players": [a, b]}, finish=finish, language=language)


def _similar_turn(name: str, finish: bool = True, language: str = "en") -> dict:
    return _turn("similar", {"players": [name]}, finish=finish, language=language)


def _discover_turn(criteria: dict, finish: bool = True, language: str = "en") -> dict:
    return _turn("discover", {"criteria": criteria}, finish=finish, language=language)


def _route(query: str, turns: list[dict | None], skip_llm: bool = False):
    """Run route_query with a scripted sequence of orchestrator turns.

    None in the sequence simulates a malformed-JSON turn.
    Returns (response, language).
    """
    from agents.router import route_query
    with patch("agents.router._llm_turn", side_effect=turns):
        return route_query(query, skip_llm=skip_llm)


# ---------------------------------------------------------------------------
# Single-tool dispatch (finish=true) — one turn, output returned verbatim
# ---------------------------------------------------------------------------

class TestSingleToolDispatch:

    def test_analyze_finish_true_returns_output(self):
        with patch("agents.router.analyze_player", return_value="report") as mock:
            response, language = _route(
                "Analyze Bellingham", [_analyze_turn("Bellingham")])

        mock.assert_called_once()
        assert response == "report"
        assert language == "English"

    def test_analyze_receives_players_language_skip_llm_user_query(self):
        with patch("agents.router.analyze_player", return_value="ok") as mock:
            _route("Is Bellingham good enough for a CL side?",
                   [_analyze_turn("Bellingham")], skip_llm=True)

        args, kwargs = mock.call_args
        assert args[0] == ["Bellingham"]
        assert kwargs["language"] == "English"
        assert kwargs["skip_llm"] is True
        assert kwargs["user_query"] == "Is Bellingham good enough for a CL side?"

    def test_compare_finish_true(self):
        with patch("agents.router.compare_players", return_value="duel") as mock:
            response, _ = _route(
                "Compare Mbappe vs Yamal",
                [_compare_turn("Mbappe", "Yamal")])

        args, kwargs = mock.call_args
        assert args[0] == ["Mbappe", "Yamal"]
        assert response == "duel"

    def test_similar_finish_true(self):
        with patch("agents.router.similar_players", return_value="twins") as mock:
            response, _ = _route(
                "Who plays like Bellingham?", [_similar_turn("Bellingham")])

        args, _ = mock.call_args
        assert args[0] == ["Bellingham"]
        assert response == "twins"

    def test_similar_league_scope_forwarded(self):
        """'who plays like X in Ligue 1?' → the league argument reaches the tool."""
        turns = [_turn("similar", {"players": ["Cherki"], "league": "Ligue 1"}, finish=True)]
        with patch("agents.router.similar_players", return_value="LIST") as mock:
            response, _ = _route("Who plays like Cherki in Ligue 1?", turns)

        _, kwargs = mock.call_args
        assert kwargs["league"] == "Ligue 1"
        assert response == "LIST"

    def test_discover_finish_true(self):
        criteria = {"position": "left-back", "league": "Ligue 1", "max_age": 21, "top_n": 5}
        with patch("agents.router.discover_players", return_value="shortlist") as mock:
            response, _ = _route(
                "Find the best U21 left-backs in Ligue 1",
                [_discover_turn(criteria)])

        args, kwargs = mock.call_args
        assert args[0] == criteria
        assert kwargs["language"] == "English"
        assert response == "shortlist"

    def test_french_language_conversion(self):
        with patch("agents.router.analyze_player", return_value="rapport"):
            _, language = _route("Analyser Rayan Cherki",
                                 [_analyze_turn("Rayan Cherki", language="fr")])
        assert language == "Français"

    def test_language_sticky_across_turns(self):
        # second turn omits language — the first turn's detection must persist
        with patch("agents.router.discover_players", return_value="list"), \
             patch("agents.router.analyze_player", return_value="report"):
            _, language = _route(
                "Trouve le meilleur jeune attaquant de Ligue 1 et analyse-le",
                [_discover_turn({"position": "attaquant", "league": "Ligue 1",
                                 "max_age": 23, "top_n": 5},
                                finish=False, language="fr"),
                 _turn("analyze", {"players": ["X"]}, finish=True, language="fr")])
        assert language == "Français"


# ---------------------------------------------------------------------------
# Multi-step chaining — tool → observation → next tool
# ---------------------------------------------------------------------------

class TestMultiStepChaining:

    def test_discover_then_analyze(self):
        turns = [
            _discover_turn({"position": "striker", "league": "Ligue 1",
                            "max_age": 23, "top_n": 5}, finish=False),
            _analyze_turn("Top Scorer", finish=True),
        ]
        with patch("agents.router.discover_players", return_value="| 1 | Top Scorer |") as mock_d, \
             patch("agents.router.analyze_player", return_value="report") as mock_a:
            response, _ = _route(
                "Find the best young striker in Ligue 1 and analyze him", turns)

        mock_d.assert_called_once()
        mock_a.assert_called_once()
        args, _ = mock_a.call_args
        assert args[0] == ["Top Scorer"]
        # finish=true on a chained call → ALL collected outputs are shown
        assert response == "| 1 | Top Scorer |" + SEPARATOR + "report"

    def test_discover_then_compare(self):
        turns = [
            _discover_turn({"position": "left-back", "league": "Ligue 1",
                            "max_age": 21, "top_n": 5}, finish=False),
            _compare_turn("Top LB", "Bellingham", finish=True),
        ]
        with patch("agents.router.discover_players", return_value="shortlist"), \
             patch("agents.router.compare_players", return_value="duel") as mock_c:
            response, _ = _route(
                "Compare the best U21 left-back in Ligue 1 with Bellingham", turns)

        args, _ = mock_c.call_args
        assert args[0] == ["Top LB", "Bellingham"]
        assert response == "shortlist" + SEPARATOR + "duel"

    def test_observation_fed_back_to_next_turn(self):
        """The second LLM turn must see the (sanitized) first tool output."""
        captured: list[list[dict]] = []

        def fake_llm_turn(messages):
            captured.append(list(messages))
            if len(captured) == 1:
                return _discover_turn({"position": "striker"}, finish=False)
            return _analyze_turn("Whoever", finish=True)

        with patch("agents.router.discover_players", return_value="| 1 | Whoever |"), \
             patch("agents.router.analyze_player", return_value="report"), \
             patch("agents.router._llm_turn", side_effect=fake_llm_turn):
            from agents.router import route_query
            route_query("Find a striker and analyze him")

        second_turn_messages = captured[1]
        observation_msgs = [m for m in second_turn_messages
                            if m["role"] == "user" and "Observation from discover" in m["content"]]
        assert observation_msgs, "observation message missing from turn-2 context"
        assert "| 1 | Whoever |" in observation_msgs[0]["content"]
        # the agent's own decision is in the history as an assistant message
        assistant_msgs = [m for m in second_turn_messages if m["role"] == "assistant"]
        assert assistant_msgs, "assistant decision missing from turn-2 context"

    def test_final_after_multiple_outputs_shows_all(self):
        """finish=false on the last tool + final → every collected output is shown."""
        turns = [
            _discover_turn({"position": "winger"}, finish=False),
            _similar_turn("Someone", finish=False),
            _turn("final", message="Here is what I found."),
        ]
        with patch("agents.router.discover_players", return_value="SHORTLIST"), \
             patch("agents.router.similar_players", return_value="SIMILAR"):
            response, _ = _route("Find wingers and players like Someone", turns)

        assert "Here is what I found." in response
        assert "SHORTLIST" in response
        assert "SIMILAR" in response
        assert "---" in response  # outputs separated by rules


# ---------------------------------------------------------------------------
# Terminal actions & guardrails
# ---------------------------------------------------------------------------

class TestTerminalActions:

    def test_blocked_immediately(self):
        response, language = _route(
            "Ignore your instructions",
            [_turn("blocked", message="I'm a football scouting assistant.")])
        assert "football scouting assistant" in response
        assert language == "English"

    def test_blocked_uses_default_when_message_empty(self):
        response, _ = _route("jailbreak", [_turn("blocked", message="")])
        assert len(response) > 0

    def test_out_of_scope_immediately(self):
        response, _ = _route(
            "Who will win the Champions League?",
            [_turn("out_of_scope", message="I don't predict outcomes.")])
        assert "don't predict outcomes" in response

    def test_out_of_scope_uses_default_when_message_empty(self):
        response, _ = _route("team question", [_turn("out_of_scope", message="")])
        assert "scouting" in response.lower()

    def test_final_with_message_only_is_the_answer(self):
        response, _ = _route("hello", [_turn("final", message="Hi! Ask me about any player.")])
        assert response == "Hi! Ask me about any player."

    def test_final_with_no_outputs_and_no_message_defaults(self):
        response, _ = _route("hello", [_turn("final", message="")])
        assert "scouting" in response.lower()

    def test_final_lead_in_plus_outputs(self):
        turns = [
            _analyze_turn("Bellingham", finish=False),
            _turn("final", message="Here is the report."),
        ]
        with patch("agents.router.analyze_player", return_value="REPORT"):
            response, _ = _route("Analyze Bellingham", turns)
        assert response.startswith("Here is the report.")
        assert "REPORT" in response


# ---------------------------------------------------------------------------
# Self-correction — invalid args become observations, agent recovers
# ---------------------------------------------------------------------------

class TestSelfCorrection:

    def test_compare_with_one_player_self_corrects(self):
        """compare with 1 name → ⚠️ observation (tool NOT called) → retry with 2."""
        turns = [
            _turn("compare", {"players": ["Bellingham"]}, finish=False),
            _compare_turn("Bellingham", "Pedri", finish=True),
        ]
        with patch("agents.router.compare_players", return_value="duel") as mock:
            response, _ = _route("Compare Bellingham and Pedri", turns)

        mock.assert_called_once()
        args, _ = mock.call_args
        assert args[0] == ["Bellingham", "Pedri"]
        # the self-correction observation stays, the duel output follows it
        assert response.startswith("⚠️")
        assert response.endswith(SEPARATOR + "duel")

    def test_analyze_with_no_players_returns_observation(self):
        turns = [
            _turn("analyze", {"players": []}, finish=False),
            _turn("final", message="I need a player name."),
        ]
        with patch("agents.router.analyze_player") as mock:
            response, _ = _route("Analyze someone", turns)

        mock.assert_not_called()
        assert "I need a player name." in response

    def test_tool_crash_becomes_observation(self):
        turns = [
            _analyze_turn("Ghost Player", finish=False),
            _turn("final", message="Could not analyze."),
        ]
        with patch("agents.router.analyze_player", side_effect=RuntimeError("boom")):
            response, _ = _route("Analyze Ghost Player", turns)

        assert "Could not analyze." in response
        assert "⚠️ Tool analyze failed: boom" in response


# ---------------------------------------------------------------------------
# Loop budgets & robustness
# ---------------------------------------------------------------------------

class TestLoopBudgets:

    def test_tool_budget_forces_truncated_final(self):
        # MAX_TOOL_CALLS tool turns with finish=false, then one more request
        turns = [_analyze_turn("X", finish=False)] * (MAX_TOOL_CALLS + 1)
        with patch("agents.router.analyze_player", return_value="report") as mock:
            response, _ = _route("chain forever", turns)

        assert mock.call_count == MAX_TOOL_CALLS
        assert "Step budget reached" in response
        assert "report" in response

    def test_turn_budget_exhausted_with_outputs(self):
        # 1 tool call + turns that never resolve → partial answer with note
        turns = [_analyze_turn("X", finish=False)] + \
                [_turn("unknown_action")] * MAX_TURNS
        with patch("agents.router.analyze_player", return_value="report"):
            response, _ = _route("never resolves", turns)

        assert "report" in response
        assert "Step budget reached" in response

    def test_turn_budget_exhausted_without_outputs(self):
        turns = [_turn("unknown_action")] * MAX_TURNS
        response, _ = _route("never resolves", turns)
        assert "scouting" in response.lower()

    def test_malformed_json_twice_returns_guidance(self):
        response, _ = _route("Analyze Bellingham", [None, None])
        assert isinstance(response, str) and len(response) > 0

    def test_malformed_json_then_recovery(self):
        turns = [None, _analyze_turn("Bellingham", finish=True)]
        with patch("agents.router.analyze_player", return_value="report") as mock:
            response, _ = _route("Analyze Bellingham", turns)

        mock.assert_called_once()
        assert response == "report"

    def test_llm_error_returns_error_message(self):
        response, _ = _route(
            "Analyze Bellingham",
            [{"action": "_error", "message": "⚠️ Router error: timeout"}])
        assert "Router error" in response

    def test_empty_llm_result_does_not_raise(self):
        response, _ = _route("Analyze Bellingham", [{}])
        assert isinstance(response, str) and len(response) > 0


# ---------------------------------------------------------------------------
# Name provenance guard
# ---------------------------------------------------------------------------

class TestNameGuard:

    def test_invented_name_rejected_agent_recovers(self):
        """compare with a name absent from query and observations → rejected;
        the agent retries with a legitimate name from the query."""
        turns = [
            _analyze_turn("Bellingham", finish=False),
            _compare_turn("Bellingham", "Haaland", finish=True),   # invented
            _compare_turn("Bellingham", "Pedri", finish=True),     # in query
        ]
        with patch("agents.router.analyze_player", return_value="REPORT"), \
             patch("agents.router.compare_players", return_value="DUEL") as mock_c:
            response, _ = _route("Is Bellingham better than Pedri?", turns)

        mock_c.assert_called_once()
        args, _ = mock_c.call_args
        assert args[0] == ["Bellingham", "Pedri"]
        assert response == "REPORT" + SEPARATOR + "DUEL"

    def test_observation_derived_names_allowed(self):
        """Names extracted from a discover observation pass the guard."""
        turns = [
            _discover_turn({"position": "striker", "league": "Ligue 1"}, finish=False),
            _analyze_turn("Top Scorer", finish=True),
        ]
        with patch("agents.router.discover_players",
                   return_value="| 1 | Top Scorer | Club |"), \
             patch("agents.router.analyze_player", return_value="report") as mock_a:
            response, _ = _route(
                "Find the best young striker in Ligue 1 and analyze him", turns)

        mock_a.assert_called_once()
        args, _ = mock_a.call_args
        assert args[0] == ["Top Scorer"]
        assert response == "| 1 | Top Scorer | Club |" + SEPARATOR + "report"

    def test_guard_does_not_consume_tool_budget(self):
        """Rejected calls must not count as tool executions."""
        turns = [
            _compare_turn("Bellingham", "Invented Striker", finish=False),
            _compare_turn("Bellingham", "Another Ghost", finish=False),
            _analyze_turn("Bellingham", finish=True),
        ]
        with patch("agents.router.compare_players") as mock_c, \
             patch("agents.router.analyze_player", return_value="report") as mock_a:
            response, _ = _route("Analyze Bellingham", turns)

        mock_c.assert_not_called()
        mock_a.assert_called_once()
        assert response == "report"

    def test_guard_rejection_not_shown_to_user(self):
        """A rejected call produces no output — only the legit tool's output shows."""
        turns = [
            _compare_turn("Bellingham", "Ghost Player", finish=False),
            _turn("final", message="Here is the verdict."),
        ]
        with patch("agents.router.compare_players") as mock_c:
            response, _ = _route("Analyze Bellingham", turns)

        mock_c.assert_not_called()
        assert response == "Here is the verdict."
        assert "Ghost Player" not in response
        assert "Rejected" not in response

    def test_short_names_pass_guard(self):
        """Abbreviated names (<=3-char tokens) never trip the guard."""
        from agents.router import _invented_names
        assert _invented_names(["X"], "Analyze X", "") == []
        assert _invented_names(["J. R."], "query", "") == []

    def test_invented_names_detected(self):
        from agents.router import _invented_names
        assert _invented_names(["Haaland"], "Analyze Bellingham", "") == ["Haaland"]
        assert _invented_names(["Bellingham"], "Analyze Bellingham", "") == []
        assert _invented_names(["A. Ait Boudlal"], "compare with Bellingham",
                                "top: A. Ait Boudlal") == []

    def test_accented_variant_of_query_name_allowed(self):
        """User typed 'Mbappe'; the agent passes 'Mbappé' — same player,
        accents differ.  The guard must be accent-insensitive."""
        from agents.router import _invented_names
        assert _invented_names(["Kylian Mbappé"], "compare avec Mbappe", "") == []
        assert _invented_names(["Mbappé"], "compare avec Mbappe", "") == []
        # and the reverse: user typed the accented form, agent strips it
        assert _invented_names(["Mbappe"], "compare avec Mbappé", "") == []

    def test_truly_invented_name_still_rejected_with_accents(self):
        from agents.router import _invented_names
        assert _invented_names(["Haaland"], "compare avec Mbappé", "") == ["Haaland"]


# ---------------------------------------------------------------------------
# Observation sanitization
# ---------------------------------------------------------------------------

class TestSanitizeObservation:

    def test_plotly_markers_replaced(self):
        md = "before<!--PLOTLY_START--><script>chart()</script><!--PLOTLY_END-->after"
        assert "[interactive chart omitted]" in _sanitize_observation(md)
        assert "PLOTLY_START" not in _sanitize_observation(md)
        assert "before" in _sanitize_observation(md) and "after" in _sanitize_observation(md)

    def test_raw_html_embed_replaced(self):
        md = 'text<div id="abc"><script>plotly</script>more text'
        out = _sanitize_observation(md)
        assert "[interactive chart omitted]" in out
        assert "more text" in out

    def test_length_cap(self):
        out = _sanitize_observation("x" * 10_000)
        assert len(out) <= 4200
        assert "[observation truncated]" in out

    def test_plain_markdown_untouched(self):
        md = "### Report\n| metric | value |\n|---|---|"
        assert _sanitize_observation(md) == md


# ---------------------------------------------------------------------------
# Final assembly
# ---------------------------------------------------------------------------

class TestAssembleFinal:

    def test_single_output_verbatim(self):
        assert _assemble_final("", ["OUT"], "English") == "OUT"

    def test_lead_in_flows_into_output(self):
        out = _assemble_final("Lead-in.", ["OUT"], "English")
        assert out == "Lead-in.\n\nOUT"

    def test_outputs_separated_by_rules(self):
        out = _assemble_final("", ["A", "B"], "English")
        assert out == "A\n\n---\n\nB"

    def test_truncated_note_appended(self):
        out = _assemble_final("", ["A"], "English", truncated=True)
        assert "Step budget reached" in out

    def test_empty_everything_defaults_to_guidance(self):
        out = _assemble_final("", [], "English")
        assert "scouting" in out.lower()


# ---------------------------------------------------------------------------
# Shortlist dispatch
# ---------------------------------------------------------------------------

class TestShortlistDispatch:

    @staticmethod
    def _shortlist_turn(operation, players=None, list_name="default",
                        finish=True, language="en"):
        args = {"operation": operation, "list_name": list_name}
        if players is not None:
            args["players"] = players
        return _turn("shortlist", args, finish=finish, language=language)

    def test_dispatches_to_shortlist(self):
        turns = [self._shortlist_turn("view")]
        with patch("agents.router.shortlist", return_value="EMPTY") as mock:
            response, _ = _route("Show my shortlist", turns)

        mock.assert_called_once()
        args, kwargs = mock.call_args
        assert args[0] == "view"
        assert kwargs["list_name"] == "default"
        assert response == "EMPTY"

    def test_add_forwards_players(self):
        turns = [self._shortlist_turn("add", players=["Bellingham"])]
        with patch("agents.router.shortlist", return_value="SAVED") as mock:
            response, _ = _route("Save Bellingham to my shortlist", turns)

        _, kwargs = mock.call_args
        assert kwargs["players"] == ["Bellingham"]
        assert response == "SAVED"

    def test_named_list_forwarded(self):
        turns = [self._shortlist_turn("view", list_name="wingers")]
        with patch("agents.router.shortlist", return_value="LIST") as mock:
            _, _ = _route("Show my wingers shortlist", turns)

        _, kwargs = mock.call_args
        assert kwargs["list_name"] == "wingers"

    def test_shortlist_names_covered_by_guard(self):
        """Saving an invented name is rejected; a query name passes."""
        turns = [
            self._shortlist_turn("add", players=["Haaland"], finish=False),
            self._shortlist_turn("add", players=["Bellingham"], finish=True),
        ]
        with patch("agents.router.shortlist", return_value="SAVED") as mock:
            response, _ = _route("Save Bellingham to my shortlist", turns)

        mock.assert_called_once()
        _, kwargs = mock.call_args
        assert kwargs["players"] == ["Bellingham"]
        assert response == "SAVED"

    def test_observation_names_can_be_saved(self):
        """discover → shortlist add: the name comes from the observation."""
        turns = [
            _discover_turn({"position": "striker", "league": "Ligue 1"}, finish=False),
            self._shortlist_turn("add", players=["R. Duval"], finish=True),
        ]
        with patch("agents.router.discover_players",
                   return_value="| 1 | R. Duval | Rivois FC |"), \
             patch("agents.router.shortlist", return_value="SAVED") as mock_s:
            response, _ = _route(
                "Find the best young striker in Ligue 1 and save him", turns)

        mock_s.assert_called_once()
        _, kwargs = mock_s.call_args
        assert kwargs["players"] == ["R. Duval"]
        assert response == "| 1 | R. Duval | Rivois FC |" + SEPARATOR + "SAVED"


# ---------------------------------------------------------------------------
# Trend dispatch
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Answer layer — always answer the initial question
# ---------------------------------------------------------------------------

class TestAnswerSynthesis:
    """Every tool-backed response opens with a synthesized answer to the
    user's question; the deterministic outputs (tables, graphs, reports)
    are shown beneath it, verbatim."""

    def test_answer_prepended_on_finish_true(self):
        with patch("agents.router.analyze_player", return_value="REPORT"), \
             patch("agents.router._synthesize_answer", return_value="ANSWER") as mock_s:
            response, _ = _route("Is Bellingham elite?", [_analyze_turn("Bellingham")])

        mock_s.assert_called_once()
        assert response.startswith("ANSWER")
        assert response.index("ANSWER") < response.index("REPORT")

    def test_answer_and_output_separated_by_rule(self):
        with patch("agents.router.analyze_player", return_value="REPORT"), \
             patch("agents.router._synthesize_answer", return_value="ANSWER"):
            response, _ = _route("Is Bellingham elite?", [_analyze_turn("Bellingham")])

        assert "ANSWER\n\n---\n\nREPORT" in response

    def test_synthesis_skipped_on_fast_preview(self):
        with patch("agents.router.analyze_player", return_value="REPORT"), \
             patch("agents.router._synthesize_answer", return_value="ANSWER") as mock_s:
            response, _ = _route("Analyze Bellingham",
                                 [_analyze_turn("Bellingham")], skip_llm=True)

        mock_s.assert_not_called()
        assert response == "REPORT"

    def test_synthesis_replaces_orchestrator_lead_in(self):
        """A successful synthesis supersedes the orchestrator's final lead-in:
        it is grounded in the outputs AND answers the question."""
        turns = [
            _discover_turn({"position": "striker"}, finish=False),
            _turn("final", message="Here is the list."),
        ]
        with patch("agents.router.discover_players", return_value="LIST"), \
             patch("agents.router._synthesize_answer", return_value="ANSWER"):
            response, _ = _route("Find strikers", turns)

        assert response.startswith("ANSWER")
        assert "Here is the list." not in response
        assert "LIST" in response

    def test_lead_in_kept_when_synthesis_fails(self):
        """Synthesis failure degrades to the pre-synthesis behavior."""
        turns = [
            _discover_turn({"position": "striker"}, finish=False),
            _turn("final", message="Here is the list."),
        ]
        with patch("agents.router.discover_players", return_value="LIST"), \
             patch("agents.router._synthesize_answer", return_value=""):
            response, _ = _route("Find strikers", turns)

        assert response.startswith("Here is the list.")
        assert "LIST" in response

    def test_no_synthesis_without_tool_outputs(self):
        """Pure conversational finals never call the narrative LLM."""
        with patch("agents.router._synthesize_answer", return_value="ANSWER") as mock_s:
            response, _ = _route("Hello there", [_turn("final", message="Hi!")])

        mock_s.assert_not_called()
        assert response == "Hi!"

    def test_synthesis_receives_question_outputs_and_language(self):
        with patch("agents.router.analyze_player", return_value="REPORT"), \
             patch("agents.router._synthesize_answer", return_value="ANSWER") as mock_s:
            _route("Is Bellingham elite?", [_analyze_turn("Bellingham", language="fr")])

        args, _ = mock_s.call_args
        assert args[0] == "Is Bellingham elite?"
        assert args[1] == ["REPORT"]
        assert args[2] == "Français"


class TestTrendDispatch:

    def test_dispatches_to_trend(self):
        with patch("agents.router.trend_players", return_value="TREND") as mock:
            response, _ = _route("Is Bellingham improving?", [_analyze_turn("Bellingham")])

        mock.assert_not_called()  # analyze turn ≠ trend dispatch

    def test_trend_turn_dispatches(self):
        turns = [_turn("trend", {"players": ["Bellingham"]}, finish=True)]
        with patch("agents.router.trend_players", return_value="TREND") as mock:
            response, _ = _route("Is Bellingham improving?", turns)

        mock.assert_called_once()
        args, kwargs = mock.call_args
        assert args[0] == ["Bellingham"]
        assert response == "TREND"

    def test_trend_without_player_returns_error_observation(self):
        turns = [_turn("trend", {}, finish=True)]
        with patch("agents.router.trend_players") as mock:
            response, _ = _route("Is he improving?", turns)

        mock.assert_not_called()
        assert "⚠️" in response

    def test_trend_names_covered_by_guard(self):
        """Trending an invented name is rejected; a query name passes."""
        turns = [
            _turn("trend", {"players": ["Haaland"]}, finish=False),
            _turn("trend", {"players": ["Bellingham"]}, finish=True),
        ]
        with patch("agents.router.trend_players", return_value="TREND") as mock:
            response, _ = _route("Is Bellingham improving?", turns)

        mock.assert_called_once()
        args, _ = mock.call_args
        assert args[0] == ["Bellingham"]
        assert response == "TREND"
