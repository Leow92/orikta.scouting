"""
Tests for ui/status.py — the live one-line thinking display.

Feeds realistic pipeline-log sequences (mirroring the exact messages the
orchestrator and tools emit) and asserts the derived status line.
"""
from __future__ import annotations
from utils.pipeline_log import LogEntry
from ui.status import thinking_line


def _logs(*messages: str) -> list[LogEntry]:
    return [LogEntry(elapsed=float(i), level="info", message=m)
            for i, m in enumerate(messages)]


class TestThinkingLine:

    def test_empty(self):
        assert thinking_line([]) == "⚙️ **Orikta** — starting…"

    def test_orchestrator_planning(self):
        line = thinking_line(_logs("[router] Orchestrator turn (mistral/mistral-5-nano)…"))
        assert "Orchestrator" in line and "planning" in line

    def test_orchestrator_thought(self):
        line = thinking_line(_logs(
            "[router] Orchestrator turn (mistral/mistral-5-nano)…",
            "[router] Action: analyze | Finish: True | Language: en",
            "[router] Thought: Single-player evaluation, one tool call answers it.",
        ))
        assert line == "🧠 **Orchestrator** — _Single-player evaluation, one tool call answers it._"

    def test_analyze_tool_shows_player(self):
        line = thinking_line(_logs(
            "[router] Tool: analyze → ['Bellingham']",
            "[analyze] Starting analysis for: Bellingham",
        ))
        assert line == "📊 **Analyze** — building the scouting report for Bellingham…"

    def test_compare_tool_shows_both_players(self):
        line = thinking_line(_logs("[router] Tool: compare → ['D. Doué', 'Mbappé']"))
        assert line == "⚔️ **Compare** — D. Doué vs Mbappé…"

    def test_similar_tool(self):
        line = thinking_line(_logs("[router] Tool: similar → ['Bellingham']"))
        assert line == "🔍 **Similar** — scanning the league pool for players like Bellingham…"

    def test_discover_tool_shows_league(self):
        line = thinking_line(_logs(
            "[router] Tool: discover → {'position': 'ailier', 'league': 'Ligue 1', 'max_age': None, 'top_n': 5}",
        ))
        assert line == "🌟 **Discover** — ranking the shortlist in Ligue 1…"

    def test_discover_without_league(self):
        line = thinking_line(_logs("[router] Tool: discover → {'position': 'striker'}"))
        assert "the league" in line

    def test_data_fetch_phases(self):
        assert "fetching player data" in thinking_line(
            _logs("[analyze] Searching API-football for 'Bellingham' (season 2026)…"))
        assert "fetching the league pool" in thinking_line(
            _logs("[analyze] Fetching league pool: La Liga (id=140), season 2026…"))

    def test_narrative_phase(self):
        for msg in (
            "[analyze] Calling LLM for scouting narrative (streaming)…",
            "[compare] Calling LLM for comparison narrative…",
            "[narrative] Calling LLM narrative (mistral/mistral-5-flash)…",
        ):
            assert "Narrative" in thinking_line(_logs(msg))

    def test_latest_step_wins(self):
        """After the tool fires, later data-fetch entries override the tool line."""
        entries = _logs(
            "[router] Tool: analyze → ['Bellingham']",
            "[analyze] Searching API-football for 'Bellingham' (season 2026)…",
        )
        assert "fetching player data" in thinking_line(entries)

    def test_finish_phase(self):
        assert "assembling the answer" in thinking_line(
            _logs("[router] finish=true — returning analyze output"))
        assert "assembling the answer" in thinking_line(
            _logs("[router] Final answer assembled (1 tool output(s))"))

    def test_unknown_logs_fall_back(self):
        assert thinking_line(_logs("[something] unrelated message")) == \
            "⚙️ **Orikta** — working…"
