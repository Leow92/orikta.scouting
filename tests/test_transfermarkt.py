# tests/test_transfermarkt.py
#
# Offline tests for the Transfermarkt enrichment: search-page parsing,
# hit matching, EUR formatting, and the persistent id mapping.
# Network calls are never made — only pure functions and the mapping db.

from __future__ import annotations

import pytest

import utils.transfermarkt as tm


SEARCH_HTML = """
<tr>
  <td><a title="Kylian Mbappé" href="/kylian-mbappe/profil/spieler/342229">…</a></td>
</tr>
<tr>
  <td><a title="E. Mbappe" href="/e-mbappe/profil/spieler/999999">…</a></td>
</tr>
"""

SEARCH_HTML_EMPTY = "<html><body>no results</body></html>"


class TestParseSearchResults:
    def test_extracts_name_id_pairs_in_order(self):
        hits = tm._parse_search_results(SEARCH_HTML)
        assert hits == [("Kylian Mbappé", 342229), ("E. Mbappe", 999999)]

    def test_dedupes_ids(self):
        dup = SEARCH_HTML + SEARCH_HTML
        assert len(tm._parse_search_results(dup)) == 2

    def test_empty_page(self):
        assert tm._parse_search_results(SEARCH_HTML_EMPTY) == []


class TestPickHit:
    HITS = [("Nicolas Pays", 1093482), ("Juan Cruz Mascia", 179297)]

    def test_surname_match_wins(self):
        assert tm._pick_hit(self.HITS, "Nicolas Pays") == 1093482

    def test_accent_insensitive(self):
        assert tm._pick_hit(
            [("Kylian Mbappé", 342229)], "Kylian Mbappe") == 342229

    def test_fallback_first_hit(self):
        assert tm._pick_hit(self.HITS, "Zzz Unknown") == 1093482

    def test_no_hits(self):
        assert tm._pick_hit([], "Nicolas Pays") is None


class TestFmtEur:
    @pytest.mark.parametrize("value,expected", [
        (200_000_000, "€200M"),
        (5_000_000, "€5M"),
        (12_500_000, "€12.5M"),
        (500_000, "€500K"),
        (50_000, "€50K"),
        (900, "€900"),
    ])
    def test_formatting(self, value, expected):
        assert tm._fmt_eur(value) == expected


class TestIdMapping:
    def test_roundtrip(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tm, "_DB_PATH", tmp_path / "tm.db")
        con = tm._db()
        con.execute("INSERT INTO tm_map VALUES (342229, 1093482, 'x', 0)")
        con.commit()
        con.close()
        # resolve with a failing session — the db hit must short-circuit
        assert tm.resolve_tm_id(342229, "Nicolas Pays") == 1093482

    def test_unknown_id_returns_none_without_network(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tm, "_DB_PATH", tmp_path / "tm.db")

        class _Boom:
            def get(self, *a, **k):
                raise RuntimeError("network disabled in tests")

        monkeypatch.setattr(tm, "_session", _Boom())
        assert tm.resolve_tm_id(None, "Nobody") is None


# ------------------ Market value charts (offline) ------------------

import time as _time


def _hist(months_ago_values: list[tuple[float, float]]) -> list[dict]:
    """[(months_ago, value_eur)] -> history dicts, oldest first."""
    now_ms = _time.time() * 1000
    pts = [
        {"date_ms": now_ms - m * 30 * 86400 * 1000, "value_eur": v,
         "value_str": tm._fmt_eur(v), "date_str": "01/01/2026",
         "club": "FC X", "age": "22"}
        for m, v in months_ago_values
    ]
    return sorted(pts, key=lambda p: p["date_ms"])


class TestMarketValueFigure:
    def test_recent_window_plotted(self):
        h = _hist([(1, 5e6), (6, 4e6), (12, 3e6), (24, 2e6)])
        fig = tm_fig_create(h)
        assert fig is not None
        xs = fig.data[0].x
        assert len(xs) == 3  # 24-months point excluded by the 18m window

    def test_sparse_window_falls_back_to_last_5(self):
        h = _hist([(30, 5e6), (36, 4e6), (42, 3e6), (48, 2e6), (54, 1e6)])
        fig = tm_fig_create(h)
        assert fig is not None
        assert len(fig.data[0].x) == 5

    def test_single_point_returns_none(self):
        assert tm_fig_create(_hist([(6, 5e6)])) is None

    def test_empty_history_returns_none(self):
        assert tm_fig_create([]) is None

    def test_duo_needs_one_plottable_side(self):
        ha = _hist([(1, 5e6), (6, 4e6), (12, 3e6)])
        hb = _hist([(40, 1e6)])  # single old point -> not plottable
        fig = tm_fig_create_duo(ha, hb, "A", "B")
        assert fig is not None
        assert len(fig.data) == 1  # only A's trace

    def test_duo_both_none(self):
        assert tm_fig_create_duo([], [], "A", "B") is None


def tm_fig_create(history):
    from ui.graph import create_market_value_figure
    return create_market_value_figure(history, "Test", "English")


def tm_fig_create_duo(ha, hb, na, nb):
    from ui.graph import create_market_value_figure_duo
    return create_market_value_figure_duo(ha, hb, na, nb, "English")


class TestSearchQueries:
    def test_compound_name_shortens(self):
        qs = tm._search_queries("Jovany Ikanga A Ngele")
        assert qs == ["Jovany Ikanga A Ngele", "Jovany Ikanga", "Ikanga"]

    def test_simple_name_unchanged(self):
        assert tm._search_queries("Nicolas Pays") == ["Nicolas Pays", "Pays"]

    def test_short_tokens_skipped(self):
        assert tm._search_queries("Al A") == ["Al A"]

    def test_empty(self):
        assert tm._search_queries("") == []
        assert tm._search_queries(None) == []


class TestResolveFallback:
    def test_falls_back_to_shorter_query(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tm, "_DB_PATH", tmp_path / "tm.db")

        class _FakeSession:
            def get(self, url, **k):
                q = url.split("query=")[1]

                class _R:
                    status_code = 200
                    text = SEARCH_HTML if q == "Jovany Ikanga" else ""

                return _R()

        monkeypatch.setattr(tm, "_session", _FakeSession())
        assert tm.resolve_tm_id(327778, "Jovany Ikanga A Ngele") == 342229

    def test_absent_player_cached_negative(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tm, "_DB_PATH", tmp_path / "tm.db")
        calls = []

        class _FakeSession:
            def get(self, url, **k):
                calls.append(url)

                class _R:
                    status_code = 200
                    text = ""

                return _R()

        monkeypatch.setattr(tm, "_session", _FakeSession())
        assert tm.resolve_tm_id(111, "Nobody Nowhere") is None
        assert len(calls) == 2          # searched (name + longest token)
        assert tm.resolve_tm_id(111, "Nobody Nowhere") is None
        assert len(calls) == 2          # second call served from the -1 cache
