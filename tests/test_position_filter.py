"""
Position-filter regression tests (second external review, item 1).

Real API response shape: pool entries often carry player.position = null,
with the real position only in statistics[].games.position. The pool filter
in build_scout_df must therefore fall back to games.position and EXCLUDE
players whose position is unknown — otherwise strikers are ranked against
defenders and every percentile is diluted.

Failing-test-first: these tests were written BEFORE the fix and failed on
the contaminated-pool behavior (null-position pool players were silently
included).
"""
from __future__ import annotations

from utils.percentile_engine import build_scout_df


def _entry(goals: float, tackles: float, minutes: int = 900,
           games_position: str | None = "Attacker") -> dict:
    """One statistics entry in the exact API-football response shape."""
    return {
        "team": {"name": "Test FC"},
        "league": {"id": 39, "name": "Premier League"},
        "games": {"appearences": 10, "minutes": minutes,
                  "position": games_position},
        "goals": {"total": goals, "assists": 0},
        "shots": {"total": 0, "on": 0},
        "passes": {"key": 0, "accuracy": "80%"},
        "tackles": {"total": tackles, "blocks": 0, "interceptions": 0},
        "duels": {"total": 0, "won": 0},
        "dribbles": {"attempts": 0, "success": 0},
        "fouls": {"committed": 0, "drawn": 0},
    }


def _pool_player(name: str, registered: str | None,
                 games_position: str | None,
                 goals: float, tackles: float) -> dict:
    """A pool entry in the exact API-football response shape."""
    return {
        "player": {"id": abs(hash(name)) % 100000, "name": name,
                    "position": registered},
        "statistics": [_entry(goals, tackles, games_position=games_position)],
    }


class TestPositionFilter:
    def test_strikers_ranked_only_against_attackers(self):
        """The reviewer's done-when: with position_filter='Attacker', the
        pool must contain ONLY attackers — registered via player.position
        OR statistics.games.position — and unknowns must be excluded."""
        target = _pool_player("Target", "Attacker", "Attacker",
                              goals=1.0, tackles=0.3)
        pool = [
            # 5 genuine attackers (>= 5 so compute_percentiles doesn't
            # fall back to 50.0): 3 registered, 2 null-registered with the
            # position only in games.position
            _pool_player("A1", "Attacker", "Attacker", 0.4, 0.1),
            _pool_player("A2", "Attacker", "Attacker", 0.5, 0.2),
            _pool_player("A3", "Attacker", "Attacker", 0.6, 0.4),
            _pool_player("A4", None, "Attacker", 0.7, 0.5),
            _pool_player("A5", None, "Attacker", 0.8, 0.25),
            # contaminants: null registered position, defender in games
            _pool_player("D1", None, "Defender", 0.0, 2.0),
            _pool_player("D2", None, "Defender", 0.0, 2.5),
            # contaminant: position unknown everywhere — must be left out
            _pool_player("U1", None, None, 0.0, 3.0),
            # registered midfielder — excluded by the filter (works today)
            _pool_player("M1", "Midfielder", "Midfielder", 0.1, 1.5),
        ]
        df = build_scout_df(target, pool, position_filter="Attacker")
        # pure attacker pool: tackles [0.1, 0.2, 0.25, 0.4, 0.5] vs 0.3
        # → 3 of 5 at or below → 60.0. Contaminated pool (current bug)
        # → 3 of 8 → 37.5.
        assert df.loc["Tackles per 90", "Percentile"] == 60.0, (
            f"expected 60.0 against a pure attacker pool, got "
            f"{df.loc['Tackles per 90', 'Percentile']} — pool contaminated")

    def test_null_registered_position_uses_games_position(self):
        """A null player.position with games.position='Attacker' counts
        as an attacker (included); games.position='Defender' is excluded."""
        target = _pool_player("Target", "Attacker", "Attacker",
                              goals=1.0, tackles=0.3)
        pool = [
            _pool_player("A1", "Attacker", "Attacker", 0.4, 0.1),
            _pool_player("A2", "Attacker", "Attacker", 0.5, 0.2),
            _pool_player("A3", "Attacker", "Attacker", 0.6, 0.4),
            _pool_player("A4", None, "Attacker", 0.7, 0.5),
            _pool_player("A5", None, "Attacker", 0.8, 0.25),
            # defender only identifiable via games.position
            _pool_player("D1", None, "Defender", 0.0, 2.0),
        ]
        df = build_scout_df(target, pool, position_filter="Attacker")
        assert df.loc["Tackles per 90", "Percentile"] == 60.0

    def test_unknown_position_excluded_from_filtered_pool(self):
        """Players with no position anywhere must be left OUT of a
        position-filtered pool (leave out unknowns)."""
        target = _pool_player("Target", "Attacker", "Attacker",
                              goals=1.0, tackles=0.3)
        pool = [
            _pool_player("A1", "Attacker", "Attacker", 0.4, 0.1),
            _pool_player("A2", "Attacker", "Attacker", 0.5, 0.2),
            _pool_player("A3", "Attacker", "Attacker", 0.6, 0.4),
            _pool_player("A4", "Attacker", "Attacker", 0.7, 0.5),
            _pool_player("A5", "Attacker", "Attacker", 0.8, 0.25),
            # unknown position, high tackles — must not drag the percentile
            _pool_player("U1", None, None, 0.0, 3.0),
        ]
        df = build_scout_df(target, pool, position_filter="Attacker")
        assert df.loc["Tackles per 90", "Percentile"] == 60.0

    def test_no_filter_keeps_everyone(self):
        """Without a position filter the pool is untouched (including
        null-position players) — the filter is opt-in."""
        target = _pool_player("Target", "Attacker", "Attacker",
                              goals=1.0, tackles=0.3)
        pool = [
            _pool_player("A1", "Attacker", "Attacker", 0.4, 0.1),
            _pool_player("A2", "Attacker", "Attacker", 0.5, 0.2),
            _pool_player("A3", "Attacker", "Attacker", 0.6, 0.4),
            _pool_player("A4", None, "Attacker", 0.7, 0.5),
            _pool_player("A5", None, None, 0.8, 0.25),
            _pool_player("D1", None, "Defender", 0.0, 2.0),
        ]
        df = build_scout_df(target, pool)  # no filter
        # everyone included: tackles [0.1,0.2,0.4,0.5,0.25,2.0] vs 0.3 → 3/6
        assert df.loc["Tackles per 90", "Percentile"] == 50.0
