# tests/test_market_value_tool.py
#
# Offline tests for the market_value tool: transposed table output,
# per-player fail-soft behavior, the player cap, and the chart selection.
# Network calls are mocked — only the tool logic is exercised.

from __future__ import annotations

import pytest

import tools.market_value as mv


HISTORY = [
    {"date_ms": 1700000000000, "value_eur": 100_000_000, "value_str": "€100M",
     "date_str": "Nov 2023", "club": "Club A", "age": 24},
    {"date_ms": 1710000000000, "value_eur": 120_000_000, "value_str": "€120M",
     "date_str": "Mar 2024", "club": "Club A", "age": 25},
    {"date_ms": 1720000000000, "value_eur": 150_000_000, "value_str": "€150M",
     "date_str": "Jul 2024", "club": "Club B", "age": 25},
]


@pytest.fixture
def haaland(monkeypatch):
    """One resolvable player with TM data."""
    monkeypatch.setattr(mv, "_resolve_player", lambda name: ("E. Haaland", 1, {}))
    monkeypatch.setattr(mv, "market_value_enrichment",
                        lambda af_id, name: {"current": HISTORY[-1],
                                             "history": HISTORY})
    return None


class TestSinglePlayer:
    def test_table_and_chart_present(self, haaland):
        out = mv.market_value_report(["Haaland"], language="English")
        assert "### 💰 Market Values" in out
        assert "| Player | Market value | Club |" in out
        assert "| **E. Haaland** | €150M (Transfermarkt, Jul 2024) | Club B |" in out
        assert "PLOTLY_START" in out

    def test_citation_row_shape(self, haaland):
        """Each player row is citable via the player's name — the pill
        shows THEIR amount only, never the club."""
        from ui.citations import metric_rows_from_tables, render_citation_tokens
        out = mv.market_value_report(["Haaland"], language="English")
        rows = metric_rows_from_tables(out)
        assert "e. haaland" in rows
        pill = render_citation_tokens("[[E. Haaland]]", rows)
        assert "E. Haaland — €150M" in pill
        assert "Club B" not in pill

    def test_french_labels(self, haaland):
        out = mv.market_value_report(["Haaland"], language="fr")
        assert "Valeurs marchandes" in out
        assert "| Joueur | Valeur marchande | Club |" in out
        assert "| **E. Haaland** |" in out


class TestMultiPlayer:
    def test_one_call_serves_five_players(self, monkeypatch):
        """The 5-player value comparison is ONE tool call, one row each."""
        names = ["A", "B", "C", "D", "E"]
        monkeypatch.setattr(
            mv, "_resolve_player",
            lambda name: (f"Player {name}", 1, {}))
        monkeypatch.setattr(
            mv, "market_value_enrichment",
            lambda af_id, name: {"current": HISTORY[-1], "history": HISTORY})
        out = mv.market_value_report(names, language="English")
        for n in names:
            assert f"| **Player {n}** | €150M" in out
        assert "€150M" in out

    def test_multi_chart_when_two_plus(self, monkeypatch):
        monkeypatch.setattr(
            mv, "_resolve_player",
            lambda name: (f"Player {name}", 1, {}))
        monkeypatch.setattr(
            mv, "market_value_enrichment",
            lambda af_id, name: {"current": HISTORY[-1], "history": HISTORY})
        out = mv.market_value_report(["A", "B"], language="English")
        assert "PLOTLY_START" in out

    def test_fail_soft_per_player(self, monkeypatch):
        """One player without TM data must not break the others."""
        def _resolve(name):
            return (f"Player {name}", 1, {})
        def _enr(af_id, name):
            return {"current": HISTORY[-1], "history": HISTORY} \
                if name == "Player A" else None
        monkeypatch.setattr(mv, "_resolve_player", _resolve)
        monkeypatch.setattr(mv, "market_value_enrichment", _enr)
        out = mv.market_value_report(["A", "B"], language="English")
        assert "| **Player A** | €150M" in out
        assert "| **Player B** | — | — |" in out

    def test_all_missing_is_an_error_message(self, monkeypatch):
        monkeypatch.setattr(mv, "_resolve_player", lambda name: None)
        out = mv.market_value_report(["Nobody"], language="English")
        assert "No market-value data" in out
        assert "PLOTLY" not in out


class TestGuards:
    def test_empty_players_rejected(self):
        out = mv.market_value_report([], language="English")
        assert "⚠️" in out

    def test_cap_at_ten(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            mv, "_resolve_player",
            lambda name: (seen.append(name) or f"Player {name}", 1, {}))
        monkeypatch.setattr(
            mv, "market_value_enrichment",
            lambda af_id, name: {"current": HISTORY[-1], "history": HISTORY})
        mv.market_value_report([str(i) for i in range(1, 13)],
                               language="English")
        assert len(seen) == 10

    def test_user_query_kwarg_accepted(self, haaland):
        """The router passes user_query — the tool must accept it (data-only
        convention: same kwarg surface as analyze/compare)."""
        out = mv.market_value_report(["Haaland"], language="English",
                                     user_query="What is Haaland worth?")
        assert "€150M" in out


class TestEdgeCases:
    def test_mixed_resolvable_and_unresolvable(self, monkeypatch):
        """An unresolvable player keeps its column ("—") while the
        resolvable one shows its value."""
        def _resolve(name):
            return ("E. Haaland", 1, {}) if name == "Haaland" else None
        monkeypatch.setattr(mv, "_resolve_player", _resolve)

        def _enrich(af_id, name):
            # Real behavior: unresolved players still get a by-name TM
            # lookup, but "Ghost" is on no sheet anywhere.
            if af_id is None and name != "Haaland":
                return None
            return {"current": HISTORY[-1], "history": HISTORY}
        monkeypatch.setattr(mv, "market_value_enrichment", _enrich)
        out = mv.market_value_report(["Haaland", "Ghost"], language="English")
        assert "€150M" in out
        assert "Ghost" in out
        assert "—" in out

    def test_short_history_no_chart(self, monkeypatch):
        """Fewer than 2 plottable points → no chart block, table only."""
        short = [HISTORY[-1]]
        monkeypatch.setattr(
            mv, "_resolve_player", lambda name: ("E. Haaland", 1, {}))
        monkeypatch.setattr(
            mv, "market_value_enrichment",
            lambda af_id, name: {"current": short[-1], "history": short})
        out = mv.market_value_report(["Haaland"], language="English")
        assert "| **E. Haaland** | €150M" in out
        assert "PLOTLY" not in out

    def test_whitespace_names_dropped(self):
        out = mv.market_value_report(["  ", ""], language="English")
        assert "⚠️" in out
