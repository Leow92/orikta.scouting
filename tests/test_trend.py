# tests/test_trend.py
#
# Unit tests for tools/trend.py — the multi-season evolution tool.
# API calls (search, season fetches, pools) are mocked; the metric
# math (stats_entry_to_per90, best_stats_entry) runs for real.

from __future__ import annotations
import pytest
from unittest.mock import patch

from tools.trend import trend_players, _verdict, _delta_cell, _season_record


# ---------------------------------------------------------------------------
# Fixtures — minimal API-football shaped objects
# ---------------------------------------------------------------------------
def _stats_entry(minutes: int, goals: int, assists: int, shots: int,
                 league_id: int = 61, team: str = "Test FC") -> dict:
    return {
        "league": {"id": league_id, "name": "Ligue 1"},
        "team": {"name": team},
        "games": {"minutes": minutes, "appearences": max(1, minutes // 80), "position": "Attacker"},
        "goals": {"total": goals, "assists": assists, "conceded": 0, "saves": 0},
        "shots": {"total": shots, "on": shots // 2},
        "passes": {"key": goals * 2, "accuracy": "75%"},
        "tackles": {"total": 5, "blocks": 2, "interceptions": 3},
        "duels": {"total": 100, "won": 50},
        "dribbles": {"attempts": 40, "success": 20},
        "fouls": {"committed": 10, "drawn": 15},
        "penalty": {"scored": 0, "missed": 0},
    }


def _player_obj(seasons_stats: dict[int, dict], name: str = "R. Duval",
                player_id: int = 1) -> dict:
    return {
        "player": {"id": player_id, "name": name, "position": "Attacker", "photo": None},
        "statistics": [entry for entry in seasons_stats.values()],
    }


def _season_objs(minutes: int, goals: int, assists: int, shots: int,
                 league_id: int = 61, team: str = "Test FC") -> list[dict]:
    """get_player_by_id-style list of one full player object."""
    return [{
        "player": {"id": 1, "name": "R. Duval", "position": "Attacker", "photo": None},
        "statistics": [_stats_entry(minutes, goals, assists, shots, league_id, team)],
    }]


GOOD_SEASON = 2026  # current_season() in tests, whatever it is at runtime


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------
class TestValidation:

    def test_needs_exactly_one_player(self):
        out = trend_players([])
        assert "exactly one player" in out

    def test_two_players_rejected(self):
        out = trend_players(["A", "B"])
        assert "exactly one player" in out


# ---------------------------------------------------------------------------
# Resolution failures
# ---------------------------------------------------------------------------
class TestResolution:

    def test_player_not_found(self):
        with patch("tools.trend.search_player", return_value=[]):
            out = trend_players(["Ghost Player"])
        assert "No player found" in out

    def test_single_season_of_data_is_not_a_trend(self):
        """A player with only one season of minutes cannot be trended."""
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player",
                   return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons",
                   return_value={GOOD_SEASON: _season_objs(900, 5, 2, 20)}):
            out = trend_players(["R. Duval"])
        assert "Not enough season history" in out


# ---------------------------------------------------------------------------
# Report content
# ---------------------------------------------------------------------------
class TestReportContent:

    @staticmethod
    def _three_seasons():
        """Improving trajectory: goals, assists, minutes all rising."""
        return {
            GOOD_SEASON - 2: _season_objs(900, 4, 1, 20, team="FC Valmont"),
            GOOD_SEASON - 1: _season_objs(1800, 12, 5, 60, team="FC Valmont"),
            GOOD_SEASON: _season_objs(2400, 18, 8, 90, team="Olympique Rivois"),
        }

    def test_report_has_title_table_and_verdict(self):
        seasons = self._three_seasons()
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player", return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons", return_value=seasons), \
             patch("tools.trend.get_league_players", return_value=[]), \
             patch("tools.trend.get_player_by_id",
                   side_effect=lambda pid, s: seasons.get(s, [])):
            out = trend_players(["R. Duval"])
        assert "Trend — R. Duval" in out
        assert "Goals per 90" in out
        assert "Minutes played" in out
        assert ("On the rise" in out) or ("Declining" in out) or ("Stable" in out)

    def test_improving_player_gets_rising_verdict(self):
        seasons = self._three_seasons()
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player", return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons", return_value=seasons), \
             patch("tools.trend.get_league_players", return_value=[]), \
             patch("tools.trend.get_player_by_id",
                   side_effect=lambda pid, s: seasons.get(s, [])):
            out = trend_players(["R. Duval"])
        assert "On the rise" in out

    def test_declining_player_gets_declining_verdict(self):
        seasons = {
            GOOD_SEASON - 2: _season_objs(2400, 18, 8, 90),
            GOOD_SEASON - 1: _season_objs(1500, 8, 3, 40),
            GOOD_SEASON: _season_objs(900, 3, 1, 15),
        }
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player", return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons", return_value=seasons), \
             patch("tools.trend.get_league_players", return_value=[]), \
             patch("tools.trend.get_player_by_id",
                   side_effect=lambda pid, s: seasons.get(s, [])):
            out = trend_players(["R. Duval"])
        assert "Declining" in out

    def test_seasons_with_zero_minutes_are_skipped(self):
        """A season with no minutes must not break the table."""
        seasons = dict(self._three_seasons())
        seasons[GOOD_SEASON - 1] = [{
            "player": {"id": 1, "name": "R. Duval", "position": "Attacker"},
            "statistics": [_stats_entry(0, 0, 0, 0)],
        }]
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player", return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons", return_value=seasons), \
             patch("tools.trend.get_league_players", return_value=[]), \
             patch("tools.trend.get_player_by_id",
                   side_effect=lambda pid, s: seasons.get(s, [])):
            out = trend_players(["R. Duval"])
        assert "Trend — R. Duval" in out
        # only two seasons with data → both must appear as columns
        assert f"{GOOD_SEASON - 2}–{str(GOOD_SEASON - 1)[2:]}" in out

    def test_all_zero_metrics_are_dropped(self):
        """An attacker's Goals Conceded per 90 (0.00 every season) is noise."""
        seasons = self._three_seasons()
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player", return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons", return_value=seasons), \
             patch("tools.trend.get_league_players", return_value=[]), \
             patch("tools.trend.get_player_by_id",
                   side_effect=lambda pid, s: seasons.get(s, [])):
            out = trend_players(["R. Duval"])
        assert "Goals Conceded per 90" not in out
        assert "Save %" not in out

    def test_french_output(self):
        seasons = self._three_seasons()
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player", return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons", return_value=seasons), \
             patch("tools.trend.get_league_players", return_value=[]), \
             patch("tools.trend.get_player_by_id",
                   side_effect=lambda pid, s: seasons.get(s, [])):
            out = trend_players(["R. Duval"], language="Français")
        assert "Tendance — R. Duval" in out
        assert "Minutes jouées" in out


# ---------------------------------------------------------------------------
# Percentile drift
# ---------------------------------------------------------------------------
class TestPercentileDrift:

    def test_drift_section_rendered_when_same_league(self):
        seasons = {
            GOOD_SEASON - 2: _season_objs(900, 4, 1, 20),
            GOOD_SEASON: _season_objs(2400, 18, 8, 90),
        }
        import pandas as pd
        df = pd.DataFrame(
            {"Percentile": [50.0, 40.0]},
            index=["Goals per 90", "Assists per 90"],
        )
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player", return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons", return_value=seasons), \
             patch("tools.trend.get_league_players", return_value=[{"p": 1}]), \
             patch("tools.trend.get_player_by_id",
                   side_effect=lambda pid, s: seasons.get(s, [])), \
             patch("tools.trend.build_scout_df", return_value=df):
            out = trend_players(["R. Duval"])
        assert "Percentile Drift" in out
        assert "50.0" in out and "40.0" in out

    def test_drift_skipped_on_cross_league_move(self):
        """Transferred between leagues → percentiles not comparable → no drift section."""
        seasons = {
            GOOD_SEASON - 2: _season_objs(900, 4, 1, 20, league_id=61),
            GOOD_SEASON: _season_objs(2400, 18, 8, 90, league_id=39),
        }
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player", return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons", return_value=seasons), \
             patch("tools.trend.get_league_players", return_value=[{"p": 1}]) as mock_pool, \
             patch("tools.trend.get_player_by_id",
                   side_effect=lambda pid, s: seasons.get(s, [])):
            out = trend_players(["R. Duval"])
        assert "Percentile Drift" not in out
        mock_pool.assert_not_called()

    def test_drift_crash_does_not_break_report(self):
        seasons = {
            GOOD_SEASON - 2: _season_objs(900, 4, 1, 20),
            GOOD_SEASON: _season_objs(2400, 18, 8, 90),
        }
        with patch("tools.trend.search_player", return_value=[_player_obj({})]), \
             patch("tools.trend.pick_best_player", return_value=_player_obj({})), \
             patch("tools.trend.get_player_seasons", return_value=seasons), \
             patch("tools.trend.get_league_players",
                   side_effect=RuntimeError("pool exploded")), \
             patch("tools.trend.get_player_by_id",
                   side_effect=lambda pid, s: seasons.get(s, [])):
            out = trend_players(["R. Duval"])
        assert "Trend — R. Duval" in out
        assert "Percentile Drift" not in out


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
class TestHelpers:

    def test_delta_cell_direction_and_bold(self):
        # significant move in either direction → bold
        assert "**" in _delta_cell("Goals per 90", 0.5)
        assert "**" in _delta_cell("Goals per 90", -0.5)
        # within threshold → not bold
        assert "**" not in _delta_cell("Goals per 90", 0.05)
        # arrows reflect raw direction
        assert _delta_cell("Goals per 90", -0.5).lstrip("*").startswith("↓")
        assert _delta_cell("Goals per 90", 0.5).lstrip("*").startswith("↑")

    def test_lower_is_better_metric_favors_decline(self):
        # Goals Conceded per 90: a decrease is the favorable outcome
        assert "**" in _delta_cell("Goals Conceded per 90", -0.5)
        assert "**" not in _delta_cell("Goals Conceded per 90", 0.05)

    def test_season_record_skips_zero_minutes(self):
        assert _season_record(2026, _season_objs(0, 0, 0, 0)) is None

    def test_season_record_extracts_fields(self):
        rec = _season_record(2026, _season_objs(1800, 10, 4, 40))
        assert rec["minutes"] == 1800
        assert rec["team"] == "Test FC"
        assert rec["league_id"] == 61
        assert "Goals per 90" in rec["metrics"]

    def test_verdict_stable_when_mixed(self):
        records = [
            {"metrics": {"Goals per 90": 0.40, "Assists per 90": 0.10},
             "minutes": 1800},
            {"metrics": {"Goals per 90": 0.42, "Assists per 90": 0.12},
             "minutes": 1800},
        ]
        out = _verdict(records, ["Goals per 90", "Assists per 90"], "English")
        assert "Stable" in out
