"""
Tests for tools/discover.py — criteria resolution, filtering, and ranking.

No live API calls. The discovery pipeline is exercised end-to-end on
_discover_core with synthetic API-football pool entries, so filtering
(position group, age, minutes) and ranking (role-fit grade) can be
asserted deterministically.
"""
from __future__ import annotations
import pytest

from tools.discover import (
    _coerce_min_minutes,
    LEAGUE_ALIASES,
    resolve_position,
    resolve_league,
    _coerce_max_age,
    _coerce_top_n,
    _discover_core,
)
from utils.percentile_engine import MIN_POOL_MINUTES


# ---------------------------------------------------------------------------
# Helpers — synthetic pool entries
# ---------------------------------------------------------------------------

def _entry(
    name: str,
    minutes: int,
    position: str,
    age: int | None = 24,
    goals: float = 0.2,
    assists: float = 0.2,
    shots: float = 1.5,
    key_passes: float = 1.0,
    tackles: float = 1.5,
    interceptions: float = 1.0,
    dribbles: float = 1.0,
    pass_acc: float = 80.0,
    team: str | None = None,
    nationality: str | None = None,
) -> dict:
    """Minimal API-football pool entry. Counts derived from per-90 rates."""
    n = minutes / 90
    info = {"name": name, "age": age, "position": position}
    if nationality:
        info["nationality"] = nationality
    return {
        "player": info,
        "statistics": [{
            "games":    {"minutes": minutes, "position": position},
            "goals":    {"total": round(goals * n), "assists": round(assists * n),
                         "saves": None, "conceded": None},
            "shots":    {"total": round(shots * n), "on": round(shots * n * 0.4)},
            "passes":   {"key": round(key_passes * n), "accuracy": pass_acc},
            "tackles":  {"total": round(tackles * n), "blocks": 2,
                         "interceptions": round(interceptions * n)},
            "duels":    {"total": 80, "won": 50},
            "dribbles": {"attempts": round(dribbles * n),
                         "success": round(dribbles * n * 0.6)},
            "fouls":    {"committed": 2, "drawn": 3},
            "league":   {"id": 39, "name": "Premier League"},
            "team":     {"name": team or f"{name} FC"},
        }],
    }


def _pool() -> list[dict]:
    """Synthetic Premier League pool: 6 attackers, 4 midfielders, 2 low-minute."""
    attackers = [
        # Elite striker: high goals + shots
        _entry("Elite Striker", 2700, "Attacker", age=26,
               goals=0.85, assists=0.15, shots=4.0, key_passes=0.7, dribbles=1.0),
        # Young elite striker
        _entry("Young Striker", 2200, "Attacker", age=20,
               goals=0.75, assists=0.20, shots=3.5, key_passes=0.9, dribbles=1.5),
        # Winger profile
        _entry("Winger One", 2500, "Attacker", age=27,
               goals=0.30, assists=0.45, shots=2.0, key_passes=2.2, dribbles=3.5),
        # Winger profile
        _entry("Winger Two", 2400, "Attacker", age=22,
               goals=0.28, assists=0.40, shots=1.9, key_passes=2.0, dribbles=3.2),
        # Modest attacker
        _entry("Modest Forward", 1800, "Attacker", age=29,
               goals=0.25, assists=0.15, shots=1.2, key_passes=0.8, dribbles=1.0),
        # Veteran striker (excluded by U21 filters)
        _entry("Veteran Striker", 2600, "Attacker", age=33,
               goals=0.60, assists=0.20, shots=3.0, key_passes=1.0, dribbles=1.0),
    ]
    midfielders = [
        _entry("Playmaker", 2700, "Midfielder", age=25,
               goals=0.10, assists=0.40, shots=0.9, key_passes=3.0,
               tackles=2.0, interceptions=1.5, pass_acc=88.0),
        _entry("Anchor", 2600, "Midfielder", age=28,
               goals=0.05, assists=0.10, shots=0.5, key_passes=0.8,
               tackles=3.2, interceptions=2.5, pass_acc=85.0),
        _entry("Box To Box", 2500, "Midfielder", age=23,
               goals=0.20, assists=0.25, shots=1.3, key_passes=1.5,
               tackles=2.8, interceptions=2.0, pass_acc=84.0),
        _entry("Young CM", 1400, "Midfielder", age=19,
               goals=0.12, assists=0.20, shots=1.0, key_passes=1.4,
               tackles=2.2, interceptions=1.8, pass_acc=82.0),
    ]
    low_minutes = [
        _entry("Fringe Player", 200, "Attacker", age=21),
        _entry("Another Fringe", 100, "Midfielder", age=25),
    ]
    return attackers + midfielders + low_minutes


# ---------------------------------------------------------------------------
# Position resolution
# ---------------------------------------------------------------------------

class TestResolvePosition:
    def test_none(self):
        assert resolve_position(None) == (None, None, None)
        assert resolve_position("") == (None, None, None)

    def test_left_back(self):
        group, hint, label = resolve_position("left-back")
        assert group == "Defender"
        assert hint == "df:fb"
        assert label == "FB/WB"

    def test_left_back_spaced(self):
        group, hint, _ = resolve_position("Left Back")
        assert group == "Defender"
        assert hint == "df:fb"

    def test_striker(self):
        group, hint, label = resolve_position("striker")
        assert group == "Attacker"
        assert hint == "fw:st"
        assert label == "ST/CF"

    def test_winger(self):
        group, hint, label = resolve_position("winger")
        assert group == "Attacker"
        assert hint == "fw:w"
        assert label == "Winger"

    def test_goalkeeper(self):
        group, hint, label = resolve_position("goalkeeper")
        assert group == "Goalkeeper"
        assert hint == "gk"
        assert label == "GK"

    def test_number_6(self):
        group, hint, _ = resolve_position("number 6")
        assert group == "Midfielder"
        assert hint == "mf:dm"

    def test_french_accented(self):
        group, hint, _ = resolve_position("milieu défensif")
        assert group == "Midfielder"
        assert hint == "mf:dm"

    def test_french_attacker(self):
        group, hint, _ = resolve_position("attaquant")
        assert group == "Attacker"
        assert hint == "fw"

    def test_generic_defender(self):
        group, hint, label = resolve_position("defender")
        assert group == "Defender"
        assert hint == "df"
        assert label == "DEF"

    def test_unknown_position_is_ignored(self):
        # unrecognized text must not silently filter to a wrong group
        assert resolve_position("regista") == (None, None, None)
        assert resolve_position("sweeper keeper hybrid") == (None, None, None)

    def test_french_winger(self):
        group, hint, label = resolve_position("ailier")
        assert group == "Attacker"
        assert hint == "fw:w"
        assert label == "Winger"

    def test_french_fullback(self):
        group, hint, _ = resolve_position("lateral")
        assert group == "Defender"
        assert hint == "df:fb"

    def test_french_center_backs(self):
        """'défenseurs centraux' must filter to Defenders graded as CB —
        previously this silently dropped the position filter."""
        for phrase in ("défenseur central", "défenseurs centraux",
                       "défenseurs centrales", "arrière central"):
            group, hint, label = resolve_position(phrase)
            assert group == "Defender", phrase
            assert hint == "df:cb", phrase
            assert label == "CB"

    def test_english_center_backs(self):
        for phrase in ("center back", "centre back", "central defender",
                       "center backs", "central defenders"):
            group, hint, _ = resolve_position(phrase)
            assert group == "Defender", phrase
            assert hint == "df:cb", phrase

    def test_english_plurals_singularized(self):
        assert resolve_position("strikers") == ("Attacker", "fw:st", "ST/CF")
        assert resolve_position("wingers") == ("Attacker", "fw:w", "Winger")
        assert resolve_position("goalkeepers") == ("Goalkeeper", "gk", "GK")
        assert resolve_position("midfielders") == ("Midfielder", "mf", "MID")
        assert resolve_position("left backs") == ("Defender", "df:fb", "FB/WB")

    def test_french_plurals_singularized(self):
        assert resolve_position("attaquants") == ("Attacker", "fw", "FWD")
        assert resolve_position("ailiers") == ("Attacker", "fw:w", "Winger")
        assert resolve_position("gardiens") == ("Goalkeeper", "gk", "GK")
        assert resolve_position("milieux defensifs") == ("Midfielder", "mf:dm", "DM (No.6)")

    def test_all_alias_values_are_valid_role_keys(self):
        """Every _DISCOVER_POSITION_ALIASES value must be a ROLE_ALIASES key —
        an invalid value silently disables the position filter."""
        from tools.discover import _DISCOVER_POSITION_ALIASES
        from tools.grading import ROLE_ALIASES
        for phrase, role_key in _DISCOVER_POSITION_ALIASES.items():
            assert role_key in ROLE_ALIASES, f"{phrase!r} → invalid role key {role_key!r}"

    def test_every_role_alias_key_resolves(self):
        """Every ROLE_ALIASES key must resolve through resolve_position to its
        own (group, role_hint) — guards against unreachable multi-word keys
        (the 'center back' day-one bug)."""
        from tools.grading import ROLE_ALIASES
        from tools.discover import POSITION_GROUP
        for key, (base, sub) in ROLE_ALIASES.items():
            group, hint, label = resolve_position(key)
            expected_hint = f"{base}:{sub}" if sub else base
            assert hint == expected_hint, f"{key!r}: expected {expected_hint!r}, got {hint!r}"
            assert group == POSITION_GROUP[base], f"{key!r}: wrong group {group!r}"

    def test_every_role_has_pretty_label(self):
        """Every reachable (base, sub) pair must have a ROLE_PRETTY label —
        no raw 'DF:FB'-style fallbacks leaking into report titles."""
        from tools.grading import ROLE_ALIASES, label_from_pair
        for base, sub in {v for v in ROLE_ALIASES.values()}:
            label = label_from_pair(base, sub)
            assert ":" not in label, f"{base}:{sub} falls back to raw label {label!r}"
            assert label.strip(), f"{base}:{sub} has empty label"

class TestClubResolution:
    def test_marseille(self):
        from tools.discover import resolve_club
        assert resolve_club("Marseille") == (61, "Ligue 1", "Olympique de Marseille")

    def test_abbreviations(self):
        from tools.discover import resolve_club
        assert resolve_club("OM")[0] == 61
        assert resolve_club("PSG") == (61, "Ligue 1", "Paris Saint Germain")
        assert resolve_club("Real Madrid") == (140, "La Liga", "Real Madrid")
        assert resolve_club("Bayern")[0] == 78

    def test_none_and_unknown(self):
        from tools.discover import resolve_club
        assert resolve_club(None) is None
        assert resolve_club("") is None
        assert resolve_club("Some Village FC") is None

    def test_team_matches(self):
        from tools.discover import _team_matches
        assert _team_matches("Olympique de Marseille", "Marseille", None)
        assert _team_matches("Marseille", "Marseille", None)
        assert _team_matches("Marseille", "OM", "Olympique de Marseille")
        assert _team_matches("Paris Saint Germain", "psg", "Paris Saint Germain")
        assert not _team_matches("Lyon", "Marseille", None)
        assert not _team_matches("", "Marseille", None)


class TestClubScopedDiscovery:
    def _club_pool(self) -> list[dict]:
        return [
            _entry("OM Star", 2700, "Midfielder", age=26, team="Olympique de Marseille",
                   goals=0.30, assists=0.40, key_passes=2.5, tackles=2.5),
            _entry("OM Rock", 2500, "Midfielder", age=28, team="Olympique de Marseille",
                   goals=0.05, assists=0.10, key_passes=0.8, tackles=3.2),
            _entry("Lyon Star", 2600, "Midfielder", age=25, team="Olympique Lyonnais",
                   goals=0.40, assists=0.50, key_passes=3.0, tackles=1.0),
            _entry("Lille Kid", 1400, "Midfielder", age=19, team="Lille",
                   goals=0.10, assists=0.15, key_passes=1.2, tackles=2.0),
        ]

    def test_club_filter_excludes_other_teams(self):
        md = _discover_core(
            self._club_pool(), "Ligue 1", 2026,
            group_filter="Midfielder", role_hint="mf", role_label="MID",
            max_age=None, top_n=10,
            club_filter="Marseille", club_canonical="Olympique de Marseille",
        )
        assert "OM Star" in md and "OM Rock" in md
        assert "Lyon Star" not in md and "Lille Kid" not in md

    def test_club_title_uses_matched_team(self):
        md = _discover_core(
            self._club_pool(), "Ligue 1", 2026,
            group_filter="Midfielder", role_hint="mf", role_label="MID",
            max_age=None, top_n=10,
            club_filter="Marseille", club_canonical="Olympique de Marseille",
        )
        assert "### 🌟 Discovery — Best MID at Olympique de Marseille" in md

    def test_club_title_french(self):
        md = _discover_core(
            self._club_pool(), "Ligue 1", 2026,
            group_filter="Midfielder", role_hint="mf", role_label="MID",
            max_age=None, top_n=10, language="Français",
            club_filter="Marseille", club_canonical="Olympique de Marseille",
        )
        assert "à Olympique de Marseille" in md

    def test_no_club_matches_message(self):
        md = _discover_core(
            self._club_pool(), "Ligue 1", 2026,
            group_filter="Midfielder", role_hint="mf", role_label="MID",
            max_age=None, top_n=10,
            club_filter="Lens", club_canonical="Lens",
        )
        assert "No players from **Lens**" in md

    def test_bare_french_milieu(self):
        group, hint, label = resolve_position("milieu")
        assert group == "Midfielder"
        assert hint == "mf"

    def test_common_phrasings_covered(self):
        """Common EN/FR position phrasings must all resolve (audit checklist)."""
        expected = {
            "goalkeeper": "gk", "keeper": "gk", "portier": "gk",
            "center back": "df:cb", "centre back": "df:cb", "sweeper": "df:cb",
            "left back": "df:fb", "right back": "df:fb", "fullback": "df:fb",
            "wing back": "df:fb", "wingback": "df:fb",
            "arriere gauche": "df:fb", "arriere droit": "df:fb", "lateral": "df:fb",
            "defensive midfielder": "mf:dm", "central midfielder": "mf:cm",
            "attacking midfielder": "mf:am", "playmaker": "mf:am",
            "meneur": "mf:am", "meneur de jeu": "mf:am",
            "wide midfielder": "mf:wm", "box to box": "mf:cm", "relayeur": "mf:cm",
            "winger": "fw:w", "left winger": "fw:w", "right winger": "fw:w",
            "ailier": "fw:w",
            "striker": "fw:st", "center forward": "fw:st", "second striker": "fw:st",
            "target man": "fw:st", "buteur": "fw:st", "avant centre": "fw:st",
            "forward": "fw", "attacker": "fw", "attaquant": "fw",
        }
        for phrase, exp_hint in expected.items():
            group, hint, label = resolve_position(phrase)
            assert hint == exp_hint, f"{phrase!r}: expected {exp_hint!r}, got {hint!r}"
            assert group is not None, f"{phrase!r}: no group"


# ---------------------------------------------------------------------------
# League resolution
# ---------------------------------------------------------------------------

class TestResolveLeague:
    def test_none_defaults_to_premier_league(self):
        league_id, name, defaulted = resolve_league(None)
        assert league_id == 39
        assert name == "Premier League"
        assert defaulted is True

    def test_ligue_1(self):
        league_id, name, defaulted = resolve_league("Ligue 1")
        assert league_id == 61
        assert name == "Ligue 1"
        assert defaulted is False

    def test_substring_match(self):
        league_id, name, _ = resolve_league("the Premier League")
        assert league_id == 39
        league_id, _, _ = resolve_league("French Ligue 1")
        assert league_id == 61

    def test_longest_alias_wins(self):
        # "serie a brazil" must resolve to Brazil (71), not Italy (135)
        league_id, name, _ = resolve_league("Serie A Brazil")
        assert league_id == 71

    def test_accented(self):
        league_id, name, _ = resolve_league("Süper Lig")
        assert league_id == 203

    def test_unknown(self):
        assert resolve_league("Some Regional League") == (None, None, False)

    def test_all_alias_ids_are_major(self):
        # every alias must map to a distinct known league id
        ids = {lid for lid, _ in LEAGUE_ALIASES.values()}
        assert 39 in ids and 61 in ids and 140 in ids


# ---------------------------------------------------------------------------
# Criteria coercion
# ---------------------------------------------------------------------------

class TestCoercion:
    def test_max_age(self):
        assert _coerce_max_age(None) is None
        assert _coerce_max_age("21") == 21
        assert _coerce_max_age(21) == 21
        assert _coerce_max_age("not a number") is None
        assert _coerce_max_age(99) is None   # implausible age
        assert _coerce_max_age(10) is None

    def test_top_n(self):
        assert _coerce_top_n(None) == 5
        assert _coerce_top_n("10") == 10
        assert _coerce_top_n(50) == 10       # clamped
        assert _coerce_top_n(0) == 1         # clamped
        assert _coerce_top_n("x") == 5

    def test_min_minutes(self):
        assert _coerce_min_minutes(None) is None
        assert _coerce_min_minutes("800") == 800
        assert _coerce_min_minutes(800) == 800
        assert _coerce_min_minutes("not a number") is None
        assert _coerce_min_minutes(-5) is None   # negative
        assert _coerce_min_minutes(9000) is None  # implausible


# ---------------------------------------------------------------------------
# Core pipeline — filtering & ranking
# ---------------------------------------------------------------------------

class TestDiscoverCore:
    def test_position_filter_excludes_other_groups(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=None, top_n=10,
        )
        assert "Playmaker" not in md
        assert "Anchor" not in md
        assert "Elite Striker" in md

    def test_age_filter(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=21, top_n=10,
        )
        assert "Young Striker" in md
        assert "Elite Striker" not in md    # age 26
        assert "Veteran Striker" not in md   # age 33

    def test_age_filter_excludes_unknown_age(self):
        pool = [_entry("No Age", 2000, "Attacker", age=None)]
        md = _discover_core(
            pool, "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=21, top_n=10,
        )
        assert "No players match" in md

    def test_minutes_filter(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=None, top_n=10,
        )
        assert "Fringe Player" not in md    # 200 min < MIN_POOL_MINUTES

    def test_min_minutes_filter(self):
        # 1500-minute floor: Young CM (1400) drops out, Playmaker (2700) stays
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Midfielder", role_hint="mf:cm", role_label="CM (No.8)",
            max_age=None, top_n=10, min_minutes=1500,
        )
        assert "Young CM" not in md
        assert "Playmaker" in md
        assert "Minimum minutes played: 1500" in md

    def test_min_minutes_note_absent_without_criterion(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Midfielder", role_hint="mf:cm", role_label="CM (No.8)",
            max_age=None, top_n=10,
        )
        assert "Minimum minutes played" not in md

    def test_striker_ranking_elite_first(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=None, top_n=10,
        )
        assert md.index("Elite Striker") < md.index("Modest Forward")
        assert md.index("Elite Striker") < md.index("Winger One")

    def test_winger_role_ranks_wingers_higher(self):
        md_st = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=None, top_n=10,
        )
        md_w = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:w", role_label="Winger",
            max_age=None, top_n=10,
        )
        # Wingers climb when the role hint switches to winger weights
        assert md_w.index("Winger One") < md_st.index("Winger One")

    def test_top_n_respected(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=None, top_n=2,
        )
        # 2 data rows + header + separator
        data_rows = [l for l in md.splitlines() if l.startswith("| ") and "---" not in l]
        assert len(data_rows) == 3  # header + 2 players

    def test_markdown_structure(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=21, top_n=5,
        )
        assert "### 🌟 Discovery — Best ST/CF in Premier League (U21)" in md
        assert "| # | Player | Club | Position | Age | Minutes | Grade | Standout metrics |" in md
        assert "/100" in md
        assert "Analyze" in md  # footer cross-sell

    def test_no_position_grades_by_own_group(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter=None, role_hint=None, role_label=None,
            max_age=None, top_n=10,
        )
        # everyone eligible appears, graded by their own position
        assert "Elite Striker" in md
        assert "Playmaker" in md

    def test_empty_candidates_message(self):
        md = _discover_core(
            [], "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=None, top_n=5,
        )
        assert "No players match" in md

    def test_french_output(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter="Attacker", role_hint="fw:st", role_label="ST/CF",
            max_age=None, top_n=5, language="Français",
        )
        assert "Joueur" in md
        assert "Poste" in md

    def test_default_league_note(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter=None, role_hint=None, role_label=None,
            max_age=None, top_n=5, league_defaulted=True,
        )
        assert "defaulting to the Premier League" in md


# ---------------------------------------------------------------------------
# Leaderboard ranking — "meilleurs buteurs" (rank_by goals / assists)
# ---------------------------------------------------------------------------
from tools.discover import _resolve_rank_by


class TestResolveRankBy:

    def test_goals_aliases(self):
        assert _resolve_rank_by("goals") == "goals"
        assert _resolve_rank_by("buteurs") == "goals"
        assert _resolve_rank_by("top scorers") == "goals"

    def test_assists_aliases(self):
        assert _resolve_rank_by("assists") == "assists"
        assert _resolve_rank_by("passeurs") == "assists"

    def test_none_and_unknown(self):
        assert _resolve_rank_by(None) is None
        assert _resolve_rank_by("") is None
        assert _resolve_rank_by("vibes") is None


class TestLeaderboardRanking:

    def test_goals_leaderboard_ranks_by_total_goals(self):
        """The top scorer by TOTAL goals must head the list, even when his
        role-fit grade is lower than a per-90 monster's."""
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter=None, role_hint=None, role_label=None,
            max_age=None, top_n=3, rank_by="goals",
        )
        # Elite Striker: 0.85 goals/90 × 2700 min = 26 goals — pool leader,
        # must be the FIRST row even though Veteran Striker grades higher
        # on some per-90 metrics
        data_rows = [l for l in md.splitlines() if l.startswith("| 1 |")]
        assert data_rows and "Elite Striker" in data_rows[0]
        assert "**26**" in data_rows[0], "total goals must be displayed in the row"

    def test_goals_leaderboard_title_and_column(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter=None, role_hint=None, role_label=None,
            max_age=None, top_n=3, rank_by="goals",
        )
        assert "Top Scorers in Premier League" in md
        assert "ranked by total goals" in md
        assert "| Goals |" in md

    def test_goals_leaderboard_french(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter=None, role_hint=None, role_label=None,
            max_age=None, top_n=3, rank_by="goals", language="Français",
        )
        assert "Classement des buteurs" in md
        assert "| Buts |" in md

    def test_assists_leaderboard(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter=None, role_hint=None, role_label=None,
            max_age=None, top_n=3, rank_by="assists",
        )
        # Winger One: 0.45 assists/90 × 2500 min = 12 assists — pool leader
        first_row = next(line for line in md.splitlines() if "Winger One" in line)
        assert "**12**" in first_row
        assert "| Assists |" in md

    def test_default_ranking_unchanged_without_rank_by(self):
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter=None, role_hint=None, role_label=None,
            max_age=None, top_n=3,
        )
        assert "| Goals |" not in md
        assert "ranked by role-fit grade" in md

    def test_leaderboard_ignores_position_grade_ordering(self):
        """A midfielder can top a goals leaderboard — grade ranking must not
        leak into the order."""
        md = _discover_core(
            _pool(), "Premier League", 2024,
            group_filter=None, role_hint=None, role_label=None,
            max_age=None, top_n=10, rank_by="goals",
        )
        lines = [l for l in md.splitlines() if l.startswith("| ") and "**" in l]
        names = [l.split("|")[2].strip("* ") for l in lines]
        # Elite Striker (25 goals) must be first; Playmaker (3 goals) must be
        # behind every attacker with more goals
        assert names[0] == "Elite Striker"
        assert names.index("Playmaker") > names.index("Young Striker")


# ---------------------------------------------------------------------------
# Big-5 combined scope — multi-league leaderboards
# ---------------------------------------------------------------------------
from unittest.mock import patch as _patch
from tools.discover import is_big5_scope, discover_players, BIG5_LEAGUE_IDS


class TestBig5Scope:

    def test_aliases(self):
        assert is_big5_scope("Big 5")
        assert is_big5_scope("5 grands championnats")
        assert is_big5_scope("marché des transferts")
        assert not is_big5_scope("Ligue 1")
        assert not is_big5_scope(None)

    def test_discover_big5_fetches_all_five_pools(self):
        """league='Big 5' must pool all five leagues and rank across them."""
        from unittest.mock import patch
        with patch("tools.discover.get_league_players",
                   return_value=[_entry("Big5 Scorer", 2000, "Attacker", age=25,
                                        goals=1.0)]) as mock_pool:
            md = discover_players({"league": "Big 5", "rank_by": "goals", "top_n": 5})
        fetched = sorted(c.args[0] for c in mock_pool.call_args_list)
        assert fetched == sorted(BIG5_LEAGUE_IDS)
        assert "Big 5 leagues" in md
        assert "Top Scorers" in md

    def test_discover_big5_leaderboard_ranks_across_leagues(self):
        """A scorer from any of the five leagues can top the combined board."""
        pools = {
            39: [_entry("PL Star", 1800, "Attacker", age=24, goals=0.9)],
            140: [_entry("LaLiga Star", 1800, "Attacker", age=24, goals=1.2)],
            78: [_entry("Bundesliga Star", 1800, "Attacker", age=24, goals=0.5)],
            135: [_entry("SerieA Star", 1800, "Attacker", age=24, goals=0.4)],
            61: [_entry("Ligue1 Star", 1800, "Attacker", age=24, goals=0.3)],
        }
        from unittest.mock import patch
        with patch("tools.discover.get_league_players",
                   side_effect=lambda lid, s, max_pages=50: pools[lid]):
            md = discover_players({"league": "Big 5", "rank_by": "goals", "top_n": 3})
        first_row = next(l for l in md.splitlines() if l.startswith("| 1 |"))
        assert "LaLiga Star" in first_row   # 1.2 goals/90 × 20 = 24 goals — top


class TestNationality:
    """Nationality criterion: coercion (FR/EN adjectives → country name),
    candidate filtering, and the Big-5 default for nationality-only queries."""

    def test_coerce_aliases(self):
        from tools.discover import _coerce_nationality
        assert _coerce_nationality("belges") == "Belgium"
        assert _coerce_nationality("Belgian") == "Belgium"
        assert _coerce_nationality("néerlandais") == "Netherlands"
        assert _coerce_nationality("Dutch") == "Netherlands"
        assert _coerce_nationality("brésiliens") == "Brazil"
        assert _coerce_nationality("marocain") == "Morocco"
        assert _coerce_nationality(None) is None
        assert _coerce_nationality("") is None
        assert _coerce_nationality("  ") is None

    def test_coerce_unknown_passthrough(self):
        # unmapped countries pass through for substring matching
        from tools.discover import _coerce_nationality
        assert _coerce_nationality("Kosovo") == "Kosovo"

    def test_nationality_matches(self):
        from tools.discover import _nationality_matches
        assert _nationality_matches("Belgium", "Belgium")
        assert _nationality_matches("Côte d'Ivoire", "cote d'ivoire")
        assert not _nationality_matches("Belgium", "France")

    def test_discover_core_filters_by_nationality(self):
        pool = [
            _entry("Belgian Star", 2000, "Attacker", age=25,
                   goals=0.8, nationality="Belgium"),
            _entry("French Star", 2000, "Attacker", age=25,
                   goals=0.9, nationality="France"),
            _entry("Other Star", 2000, "Attacker", age=25,
                   goals=0.7, nationality="Spain"),
        ]
        md = _discover_core(pool, "Big 5 leagues", 2026,
                            group_filter=None, role_hint=None, role_label=None,
                            max_age=None, top_n=5, rank_by="goals",
                            nationality_filter="Belgium")
        assert "Belgian Star" in md
        assert "French Star" not in md
        assert "Other Star" not in md

    def test_nationality_query_without_league_defaults_to_big5(self):
        """'best Belgian players' (no league) must pool all five leagues,
        not just the default league."""
        from unittest.mock import patch
        pools = {
            39: [_entry("PL Belgian", 1800, "Attacker", age=24,
                        goals=0.9, nationality="Belgium")],
            140: [], 78: [], 135: [], 61: [],
        }
        with patch("tools.discover.get_league_players",
                   side_effect=lambda lid, s, max_pages=50: pools[lid]) as mp:
            md = discover_players({"nationality": "belges", "top_n": 5})
        fetched = sorted(c.args[0] for c in mp.call_args_list)
        assert fetched == sorted(BIG5_LEAGUE_IDS)
        assert "PL Belgian" in md

    def test_nationality_no_candidates_message(self):
        pool = [
            _entry("French Star", 2000, "Attacker", age=25,
                   goals=0.9, nationality="France"),
        ]
        md = _discover_core(pool, "Big 5 leagues", 2026,
                           group_filter=None, role_hint=None, role_label=None,
                           max_age=None, top_n=5, rank_by="goals",
                           nationality_filter="Belgium")
        assert "Belgium" in md
        assert "⚠️" in md
