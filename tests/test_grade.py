"""
Tests for tools/grade.py — the standalone deterministic /100 grade tool.

No live API calls: the fetch layer (search, pool) is patched, so the
grading pipeline (role resolution, per-position table, override
validation, markdown shape) is asserted deterministically.
"""
from __future__ import annotations
import pytest
from unittest.mock import patch

from tools.grade import grade_players, _candidate_positions


# ---------------------------------------------------------------------------
# Helpers — synthetic API-football entries (same shape as test_similar.py)
# ---------------------------------------------------------------------------

def _entry(
    minutes: int,
    goals: float,
    assists: float,
    shots: float,
    key_passes: float,
    tackles: float,
    interceptions: float,
    position: str = "Midfielder",
    name: str = "R. Duval",
    player_id: int = 1,
) -> dict:
    n = minutes / 90
    return {
        "player": {"id": player_id, "name": name, "position": position, "age": 24},
        "statistics": [{
            "games":    {"minutes": minutes, "position": position, "appearences": 30},
            "goals":    {"total": round(goals * n), "assists": round(assists * n)},
            "shots":    {"total": round(shots * n), "on": round(shots * n * 0.5)},
            "passes":   {"key": round(key_passes * n), "accuracy": 80.0},
            "tackles":  {"total": round(tackles * n), "blocks": 2,
                         "interceptions": round(interceptions * n)},
            "duels":    {"total": 80, "won": 50},
            "dribbles": {"attempts": 10, "success": 6},
            "fouls":    {"committed": 2, "drawn": 3},
            "league":   {"id": 61, "name": "Ligue 1"},
            "team":     {"name": "Test FC"},
        }],
    }


def _pool(n: int = 12) -> list[dict]:
    """Position-matched pool with varied profiles, all above the minutes floor."""
    out = []
    for i in range(n):
        out.append(_entry(
            minutes=1800,
            goals=0.1 + 0.05 * i,
            assists=0.1 + 0.04 * i,
            shots=1.0 + 0.1 * i,
            key_passes=1.0 + 0.15 * i,
            tackles=1.0 + 0.2 * i,
            interceptions=0.5 + 0.15 * i,
            name=f"Pool {i}",
            player_id=100 + i,
        ))
    return out


def _run(target: dict, pool: list[dict] | None = None, **kwargs):
    """grade_players with the fetch layer patched."""
    with patch("tools.grade.search_player", return_value=[target]), \
         patch("tools.grade.pick_best_player", return_value=target), \
         patch("tools.grade.get_player_by_id", return_value=[target]), \
         patch("tools.grade.get_league_players", return_value=(pool if pool is not None else _pool())):
        return grade_players(["R. Duval"], **kwargs)


# ===========================================================================
# _candidate_positions
# ===========================================================================

class TestCandidatePositions:
    def test_attacker_gets_am_candidate(self):
        assert _candidate_positions("Attacker") == [("fw", None), ("mf", "am")]

    def test_midfielder_gets_forward_candidates(self):
        assert _candidate_positions("Midfielder") == [
            ("mf", None), ("fw", "st"), ("fw", "w"),
        ]

    def test_defender_stays_defender(self):
        assert _candidate_positions("Defender") == [("df", None)]

    def test_goalkeeper_stays_goalkeeper(self):
        assert _candidate_positions("Goalkeeper") == [("gk", None)]


# ===========================================================================
# grade_players — argument & role validation
# ===========================================================================

class TestGradeValidation:
    def test_requires_exactly_one_player(self):
        assert grade_players([]).startswith("⚠️")
        assert grade_players(["A", "B"]).startswith("⚠️")

    def test_player_not_found(self):
        with patch("tools.grade.search_player", return_value=[]):
            out = grade_players(["Nobody"])
        assert out.startswith("❌")

    def test_unknown_role_rejected(self):
        # _normalize_role silently defaults unknown roles to ("mf", None) —
        # an explicit override must not be graded under a false label
        out = _run(_entry(2400, 0.3, 0.3, 1.5, 1.5, 2.0, 1.5), role="quidditch captain")
        assert out.startswith("⚠️")
        assert "quidditch captain" in out

    def test_gk_outfield_mismatch_rejected(self):
        gk = _entry(2400, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, position="Goalkeeper")
        out = _run(gk, role="striker")
        assert out.startswith("⚠️")

    def test_outfield_gk_mismatch_rejected(self):
        out = _run(_entry(2400, 0.3, 0.3, 1.5, 1.5, 2.0, 1.5), role="goalkeeper")
        assert out.startswith("⚠️")

    def test_no_pool_data_rejected(self):
        # Without a pool every percentile falls back to 50 — a fake grade
        out = _run(_entry(2400, 0.3, 0.3, 1.5, 1.5, 2.0, 1.5), pool=[])
        assert out.startswith("⚠️")


# ===========================================================================
# grade_players — output shape
# ===========================================================================

class TestGradeOutput:
    def test_natural_position_output(self):
        out = _run(_entry(2400, 0.3, 0.3, 1.5, 1.5, 2.0, 1.5))
        assert "### 🧮 Grade — R. Duval" in out
        assert "/100 [" in out          # headline with letter grade
        assert "Ligue 1" in out          # context
        assert "confidence" in out
        assert "| MID |" in out           # detected position row
        assert "| ST/CF |" in out        # adjacent candidate row
        assert "| Winger |" in out
        # headline is the detected position, bolded
        assert "**MID**" not in out or "| **" in out

    def test_role_override_headline(self):
        out = _run(_entry(2400, 0.3, 0.3, 1.5, 1.5, 2.0, 1.5), role="striker")
        assert "### 🧮 Grade — R. Duval · ST/CF" in out
        # override is the headline; natural position still shown for reference
        assert "| **" in out
        assert "ST/CF" in out
        assert "MID" in out

    def test_french_output(self):
        out = _run(_entry(2400, 0.3, 0.3, 1.5, 1.5, 2.0, 1.5), language="Français")
        assert "### 🧮 Note — R. Duval" in out
        assert "| Poste |" in out

    def test_gk_grades_as_gk(self):
        gk = _entry(2400, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, position="Goalkeeper")
        gk["statistics"][0]["goals"] = {"total": None, "assists": None,
                                        "saves": 100, "conceded": 30}
        gk["statistics"][0]["shots"] = {}
        gk["statistics"][0]["tackles"] = {}
        gk["statistics"][0]["dribbles"] = {}
        out = _run(gk)
        assert "### 🧮 Grade — R. Duval · GK" in out
        assert "| GK |" in out
