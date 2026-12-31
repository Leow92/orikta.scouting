# tools/discover.py
#
# Player discovery: rank a league pool against user criteria (position, age,
# league) and return the top-N shortlist by role-fit grade.
# Deterministic only — no LLM call, fully reproducible.

from __future__ import annotations
from typing import Optional
import unicodedata

import pandas as pd

from utils.api_football import (
    best_stats_entry, get_league_players, current_season,
)
from utils.percentile_engine import stats_entry_to_per90, MIN_POOL_MINUTES
from tools.analyze import _t
from tools.grading import ROLE_ALIASES, compute_grade, label_from_pair
from tools.similar import (
    GK_ONLY_METRICS, _get_pool_position, _pct_from_arrays, _precompute_pool_arrays,
)
import utils.pipeline_log as pipeline_log

TOP_N_DEFAULT = 5
TOP_N_MAX = 10
POOL_MAX_PAGES = 50

# ------------------------------------------------------------------
# League resolution
# ------------------------------------------------------------------

# alias (lowercase) → (league_id, display name).  IDs mirror MAJOR_LEAGUE_IDS
# in utils/api_football.py.
LEAGUE_ALIASES: dict[str, tuple[int, str]] = {
    alias: (league_id, name)
    for aliases, league_id, name in [
        (["premier league", "epl", "england", "english premier league"], 39, "Premier League"),
        (["efl championship", "championship"], 40, "EFL Championship"),
        (["la liga", "laliga", "spain", "laliga santander"], 140, "La Liga"),
        (["segunda division", "laliga 2"], 141, "Segunda División"),
        (["bundesliga", "germany", "german bundesliga"], 78, "Bundesliga"),
        (["2 bundesliga", "2. bundesliga"], 79, "2. Bundesliga"),
        (["serie a", "italy", "italian serie a"], 135, "Serie A"),
        (["serie b", "italian serie b"], 136, "Serie B"),
        (["ligue 1", "france", "ligue un"], 61, "Ligue 1"),
        (["ligue 2", "ligue 2 france"], 62, "Ligue 2"),
        (["eredivisie", "netherlands"], 88, "Eredivisie"),
        (["primeira liga", "portugal", "liga portugal"], 94, "Primeira Liga"),
        (["super lig", "süper lig", "turkey", "super lig turkey"], 203, "Süper Lig"),
        (["jupiler pro league", "belgium", "belgian pro league"], 144, "Jupiler Pro League"),
        (["scottish premiership", "scotland"], 207, "Scottish Premiership"),
        (["super league greece", "greece"], 197, "Super League 1"),
        (["eliteserien", "norway"], 119, "Eliteserien"),
        (["allsvenskan", "sweden"], 113, "Allsvenskan"),
        (["mls", "major league soccer", "usa"], 253, "MLS"),
        (["liga mx", "mexico"], 262, "Liga MX"),
        (["primera division argentina", "argentina", "argentine primera division"], 128, "Primera División"),
        (["serie a brazil", "brazil", "brasileirao"], 71, "Série A"),
        (["saudi pro league", "saudi arabia", "saudi league"], 307, "Saudi Pro League"),
    ]
    for alias in aliases
}

DEFAULT_LEAGUE = (39, "Premier League")

# Multi-league scope — "les 5 grands championnats", transfer market, etc.
BIG5_LEAGUE_IDS = [39, 140, 78, 135, 61]        # PL, La Liga, Bundesliga, Serie A, Ligue 1
BIG5_LABEL = "Big 5 leagues"
BIG5_ALIASES = {
    "big 5", "big five", "big 5 leagues", "big five leagues", "top 5", "top five",
    "5 grands championnats", "cinq grands championnats", "grands championnats",
    "major leagues", "major european leagues", "europe", "european leagues",
    "transfer market", "transfert", "marche des transferts", "marché des transferts",
}


def is_big5_scope(league_raw) -> bool:
    """True when the league argument means the combined Big-5 pool."""
    if not league_raw or not str(league_raw).strip():
        return False
    key = " ".join(str(league_raw).lower().replace(".", "").replace("-", " ").split())
    return key in BIG5_ALIASES

# ------------------------------------------------------------------
# Club resolution
# ------------------------------------------------------------------

# Nationality alias → canonical API-football nationality (player.nationality
# holds English country names: "Belgium", "France"...).  Query adjectives
# ("belges", "Belgian") never substring-match the country name, so the
# common football nations are mapped explicitly; anything else falls back
# to accent-insensitive substring matching against the data value.
_NATIONALITY_ALIASES = {
    "belge": "Belgium", "belges": "Belgium", "belgian": "Belgium",
    "belgium": "Belgium",
    "france": "France", "francais": "France", "francaise": "France",
    "french": "France",
    "pays bas": "Netherlands", "netherlands": "Netherlands",
    "neerlandais": "Netherlands", "hollandais": "Netherlands",
    "dutch": "Netherlands", "holland": "Netherlands", "hollande": "Netherlands",
    "bresil": "Brazil", "bresilien": "Brazil", "bresiliens": "Brazil",
    "brazil": "Brazil", "brazilian": "Brazil",
    "angleterre": "England", "anglais": "England", "anglaise": "England",
    "england": "England", "english": "England",
    "espagne": "Spain", "espagnol": "Spain", "espagnols": "Spain",
    "spain": "Spain", "spanish": "Spain",
    "allemagne": "Germany", "allemand": "Germany", "allemands": "Germany",
    "germany": "Germany", "german": "Germany",
    "portugal": "Portugal", "portugais": "Portugal",
    "italie": "Italy", "italien": "Italy", "italiens": "Italy",
    "italy": "Italy", "italian": "Italy",
    "argentine": "Argentina", "argentin": "Argentina",
    "argentina": "Argentina",
    "croatie": "Croatia", "croate": "Croatia", "croatia": "Croatia",
    "maroc": "Morocco", "marocain": "Morocco", "morocco": "Morocco",
    "algerie": "Algeria", "algerien": "Algeria", "algeria": "Algeria",
    "senegal": "Senegal", "senegalais": "Senegal",
    "japon": "Japan", "japonais": "Japan", "japan": "Japan",
    "danemark": "Denmark", "danois": "Denmark", "denmark": "Denmark",
    "pologne": "Poland", "polonais": "Poland", "poland": "Poland",
    "uruguay": "Uruguay", "uruguayen": "Uruguay",
    "colombie": "Colombia", "colombien": "Colombia", "colombia": "Colombia",
}


def _coerce_nationality(raw) -> Optional[str]:
    """Free-text nationality → canonical data value (or None).

    Known aliases map to the API-football country name; unknown inputs are
    kept as-is so the substring matcher can still try (e.g. "Kosovo").
    """
    if not raw or not str(raw).strip():
        return None
    key = _strip_accents(str(raw).lower().strip())
    return _NATIONALITY_ALIASES.get(key, str(raw).strip())


def _nationality_matches(value: str, filter_str: str) -> bool:
    """Accent/case-insensitive substring match in both directions."""
    a = _strip_accents(value.lower())
    b = _strip_accents(filter_str.lower())
    return b in a or a in b


# Club alias → (league_id, league_name, canonical team name).  A club query
# without a league needs the league to fetch the pool; this map covers all
# Ligue 1 clubs plus big-5 heavyweights.  Unknown clubs fall back to asking
# the user for the league.
_CLUB_LEAGUE_ENTRIES = [
    # Ligue 1
    (["marseille", "om"], 61, "Ligue 1", "Olympique de Marseille"),
    (["paris saint germain", "psg", "paris sg"], 61, "Ligue 1", "Paris Saint Germain"),
    (["lyon", "ol"], 61, "Ligue 1", "Olympique Lyonnais"),
    (["monaco", "as monaco"], 61, "Ligue 1", "Monaco"),
    (["lille", "losc"], 61, "Ligue 1", "Lille"),
    (["rennes", "srfc"], 61, "Ligue 1", "Rennes"),
    (["nice", "ogc nice"], 61, "Ligue 1", "Nice"),
    (["lens", "rcl", "rc lens"], 61, "Ligue 1", "Lens"),
    (["saint etienne", "asse"], 61, "Ligue 1", "Saint Etienne"),
    (["strasbourg", "racing strasbourg"], 61, "Ligue 1", "Strasbourg"),
    (["nantes", "fcn"], 61, "Ligue 1", "Nantes"),
    (["toulouse", "tfc"], 61, "Ligue 1", "Toulouse"),
    (["brest", "sb29", "stade brestois"], 61, "Ligue 1", "Brest"),
    (["auxerre", "aja"], 61, "Ligue 1", "Auxerre"),
    (["le havre", "hac"], 61, "Ligue 1", "Le Havre"),
    (["angers", "sco angers"], 61, "Ligue 1", "Angers"),
    (["metz", "fc metz"], 61, "Ligue 1", "Metz"),
    (["montpellier", "mhsc"], 61, "Ligue 1", "Montpellier"),
    (["paris fc", "pfc"], 61, "Ligue 1", "Paris FC"),
    (["lorient", "fcl"], 61, "Ligue 1", "Lorient"),
    # Premier League
    (["manchester city", "man city"], 39, "Premier League", "Manchester City"),
    (["arsenal"], 39, "Premier League", "Arsenal"),
    (["liverpool"], 39, "Premier League", "Liverpool"),
    (["chelsea"], 39, "Premier League", "Chelsea"),
    (["manchester united", "man utd", "manchester utd"], 39, "Premier League", "Manchester United"),
    (["tottenham", "spurs"], 39, "Premier League", "Tottenham"),
    (["newcastle", "newcastle united"], 39, "Premier League", "Newcastle"),
    # La Liga
    (["real madrid"], 140, "La Liga", "Real Madrid"),
    (["barcelona", "barca", "fc barcelona"], 140, "La Liga", "Barcelona"),
    (["atletico madrid", "atletico", "atleti"], 140, "La Liga", "Atletico Madrid"),
    # Bundesliga
    (["bayern munich", "bayern"], 78, "Bundesliga", "Bayern Munich"),
    (["dortmund", "bvb", "borussia dortmund"], 78, "Bundesliga", "Dortmund"),
    (["leverkusen", "bayer leverkusen"], 78, "Bundesliga", "Leverkusen"),
    (["leipzig", "rb leipzig"], 78, "Bundesliga", "Leipzig"),
    # Serie A
    (["inter", "internazionale", "inter milan"], 135, "Serie A", "Inter"),
    (["ac milan", "milan"], 135, "Serie A", "AC Milan"),
    (["juventus", "juve"], 135, "Serie A", "Juventus"),
    (["napoli"], 135, "Serie A", "Napoli"),
]

CLUB_LEAGUES: dict[str, tuple[int, str, str]] = {
    alias: (league_id, league_name, team)
    for aliases, league_id, league_name, team in _CLUB_LEAGUE_ENTRIES
    for alias in aliases
}


def resolve_club(club_raw: Optional[str]) -> Optional[tuple[int, str, str]]:
    """Map a free-text club → (league_id, league_name, canonical team name).

    Returns None when the club isn't in the map — the caller then asks the
    user to specify the league.
    """
    if not club_raw or not str(club_raw).strip():
        return None
    key = _strip_accents(" ".join(str(club_raw).lower().replace(".", "").replace("-", " ").split()))
    if key in CLUB_LEAGUES:
        return CLUB_LEAGUES[key]
    tokens = set(key.split())
    # longest alias first so partial mentions still resolve ("fc barcelona")
    for alias in sorted(CLUB_LEAGUES, key=len, reverse=True):
        # short aliases ("om", "psg") must be standalone words — "om" must
        # not match inside "some village fc"
        if alias in tokens:
            return CLUB_LEAGUES[alias]
        if len(alias) >= 4 and alias in key:
            return CLUB_LEAGUES[alias]
        if len(key) >= 4 and key in alias:
            return CLUB_LEAGUES[alias]
    return None

# ------------------------------------------------------------------
# Position resolution
# ------------------------------------------------------------------

# API-football pools only expose the generic group in games.position
# (Defender / Midfielder / Attacker / Goalkeeper).  The group is used to
# filter the pool; the specific role is used as grading weight hint.
POSITION_GROUP = {"df": "Defender", "mf": "Midfielder", "fw": "Attacker", "gk": "Goalkeeper"}

# Multi-word / French phrasings the router may extract, mapped to ROLE_ALIASES keys.
_DISCOVER_POSITION_ALIASES: dict[str, str] = {
    "left back": "lb", "right back": "rb",
    "left wing back": "lwb", "right wing back": "rwb",
    "centre back": "cb", "center half": "cb", "centre half": "cb",
    "central defender": "cb",
    "number 6": "dm", "number 8": "cm", "number 9": "st", "number 10": "am",
    "false 9": "st", "false nine": "st",
    "left winger": "lw", "right winger": "rw",
    "box to box": "cm", "deep lying playmaker": "dm", "pivot": "dm",
    "target man": "st", "inside forward": "winger",
    "wing back": "wingback", "sweeper": "cb",
    "playmaker": "am", "second striker": "st",
    # French
    "gardien": "gk", "defenseur": "df", "milieu": "mf",
    "milieu defensif": "dm", "milieu offensif": "am", "milieu central": "cm",
    "attaquant": "fw",
    "ailier": "winger", "ailier gauche": "lw", "ailier droit": "rw",
    "avant centre": "st", "lateral": "fullback",
    # French center-backs — plural -ux/-es forms don't fold via _singularize
    "defenseur central": "cb", "defenseur centrale": "cb",
    "defenseurs centraux": "cb", "defenseurs centrales": "cb",
    "arriere central": "cb",
    # French irregular plurals (-x) that don't fold via _singularize
    "milieux": "mf", "milieux defensifs": "dm",
    "milieux offensifs": "am", "milieux centraux": "cm",
    # French — additional common phrasings
    "portier": "gk",
    "arriere gauche": "lb", "arriere droit": "rb",
    "meneur": "am", "meneur de jeu": "am",
    "relayeur": "cm", "buteur": "st",
}


def _singularize(key: str) -> str:
    """Crude plural fold for the last token: strikers→striker,
    attaquants→attaquant, goalkeepers→goalkeeper.  Irregular French
    plurals (-ux, -ales) live in the alias table instead."""
    tokens = key.split()
    if not tokens:
        return key
    if tokens[-1].endswith("s") and not tokens[-1].endswith("ss"):
        tokens[-1] = tokens[-1][:-1]
    return " ".join(tokens)


def _strip_accents(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode()


def resolve_position(position_raw: Optional[str]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Map free-text position → (pool group filter, role_hint, pretty label).

    Returns (None, None, None) when no position was requested or the text
    can't be mapped to a known role — an unrecognized position must not
    silently filter the pool down to a wrong group.
    """
    if not position_raw or not str(position_raw).strip():
        return None, None, None
    key = _strip_accents(" ".join(str(position_raw).lower().replace("-", " ").split()))
    for candidate in (key, _singularize(key)):
        # alias table first, then multi-word ROLE_ALIASES keys directly
        # ("center back", "defensive midfielder", …)
        mapped = _DISCOVER_POSITION_ALIASES.get(candidate)
        if mapped is None and candidate in ROLE_ALIASES:
            mapped = candidate
        if mapped in ROLE_ALIASES:
            base, sub = ROLE_ALIASES[mapped]
            group = POSITION_GROUP.get(base)
            role_hint = f"{base}:{sub}" if sub else base
            return group, role_hint, label_from_pair(base, sub)
    return None, None, None


def resolve_league(league_raw: Optional[str]) -> tuple[Optional[int], Optional[str], bool]:
    """Map free-text league → (league_id, display name, defaulted).

    Unknown league names return (None, None, False) so the caller can ask
    the user to pick a supported competition.  A missing league defaults
    to the Premier League (defaulted=True).
    """
    if not league_raw or not str(league_raw).strip():
        lid, name = DEFAULT_LEAGUE
        return lid, name, True
    key = _strip_accents(" ".join(str(league_raw).lower().replace(".", "").replace("-", " ").split()))
    if key in LEAGUE_ALIASES:
        return LEAGUE_ALIASES[key][0], LEAGUE_ALIASES[key][1], False
    # longest alias first so "serie a brazil" resolves to the Brazilian
    # Série A rather than Italy's "serie a"
    for alias in sorted(LEAGUE_ALIASES, key=len, reverse=True):
        if alias in key:
            return LEAGUE_ALIASES[alias][0], LEAGUE_ALIASES[alias][1], False
    return None, None, False


# Ranking metrics for leaderboard queries ("meilleurs buteurs" → goals)
_RANK_ALIASES: dict[str, set[str]] = {
    "goals": {
        "goals", "goal", "scorer", "scorers", "top scorer", "top scorers",
        "goalscorer", "goalscorers", "buteur", "buteurs", "buts",
    },
    "assists": {
        "assists", "assist", "passeur", "passeurs", "passes decisives",
        "passes décisives", "top assists", "top assisters",
    },
}


def _resolve_rank_by(value) -> Optional[str]:
    """Map free-text ranking metric → 'goals' | 'assists' | None."""
    if not value or not str(value).strip():
        return None
    key = " ".join(str(value).lower().replace(".", "").replace("-", " ").split())
    for metric, aliases in _RANK_ALIASES.items():
        if key in aliases:
            return metric
    return None


def _coerce_max_age(value) -> Optional[int]:
    if value is None:
        return None
    try:
        age = int(value)
    except (TypeError, ValueError):
        return None
    return age if 15 <= age <= 45 else None


def _coerce_min_minutes(value) -> Optional[int]:
    """Minimum-minutes criterion: None when absent/invalid.  Bounds keep a
    mistyped value from emptying the pool (or accepting nonsense)."""
    if value is None:
        return None
    try:
        mins = int(value)
    except (TypeError, ValueError):
        return None
    return mins if 0 <= mins <= 5000 else None


def _coerce_top_n(value) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return TOP_N_DEFAULT
    return max(1, min(TOP_N_MAX, n))


def _team_matches(pool_team: str, club_raw: str, canonical: Optional[str]) -> bool:
    """Accent-insensitive club match, substring in both directions so
    'Marseille' matches 'Olympique de Marseille' and 'OM' matches via
    its canonical name."""
    t = _strip_accents((pool_team or "").lower())
    if not t:
        return False
    probes = [_strip_accents(club_raw.lower())]
    if canonical:
        probes.append(_strip_accents(canonical.lower()))
    return any(p and (p in t or t in p) for p in probes)


# ------------------------------------------------------------------
# Core pipeline
# ------------------------------------------------------------------

def _discover_core(
    pool: list[dict],
    league_name: str,
    season: int,
    group_filter: Optional[str],
    role_hint: Optional[str],
    role_label: Optional[str],
    max_age: Optional[int],
    top_n: int,
    language: str = "English",
    league_defaulted: bool = False,
    club_filter: Optional[str] = None,
    club_canonical: Optional[str] = None,
    rank_by: Optional[str] = None,
    min_minutes: Optional[int] = None,
    nationality_filter: Optional[str] = None,
) -> str:
    """Rank the pool and build the shortlist markdown. Called by discover_players."""

    # ---- 1. Percentile reference arrays from the full eligible pool ----
    eligible_metrics: list[dict] = []
    for p in pool:
        pe = best_stats_entry(p)
        if pe is None:
            continue
        pm = stats_entry_to_per90(pe)
        if pm.get("Minutes", 0) < MIN_POOL_MINUTES:
            continue
        eligible_metrics.append(pm)
    arrays = _precompute_pool_arrays(eligible_metrics)
    pipeline_log.log(f"[discover] Eligible pool players: {len(eligible_metrics)}")

    # ---- 2. Filter candidates ----
    candidates: list[tuple[dict, dict, dict]] = []  # (player_obj, per90, best entry)
    matched_team: Optional[str] = None
    for p in pool:
        pe = best_stats_entry(p)
        if pe is None:
            continue
        pm = stats_entry_to_per90(pe)
        if pm.get("Minutes", 0) < MIN_POOL_MINUTES:
            continue
        if min_minutes is not None and pm.get("Minutes", 0) < min_minutes:
            continue
        if group_filter:
            pos = _get_pool_position(p)
            if pos and pos != group_filter:
                continue
        if club_filter:
            team_name = (pe.get("team") or {}).get("name", "") or ""
            if not _team_matches(team_name, club_filter, club_canonical):
                continue
            if matched_team is None:
                matched_team = team_name
        if nationality_filter:
            nat = ((p.get("player") or {}).get("nationality")) or ""
            if not nat or not _nationality_matches(nat, nationality_filter):
                continue
        info = p.get("player") or {}
        age = info.get("age")
        if max_age is not None and (age is None or int(age) > max_age):
            continue
        candidates.append((p, pm, pe))
    pipeline_log.log(f"[discover] Candidates after filters: {len(candidates)}")

    if not candidates:
        if club_filter:
            return _t(
                f"⚠️ No players from **{club_filter}** match these criteria in "
                f"{league_name}. Check the club name, or widen the filters.",
                f"⚠️ Aucun joueur de **{club_filter}** ne correspond à ces critères "
                f"en {league_name}. Vérifiez le nom du club ou élargissez les filtres.",
                language,
            )
        if nationality_filter:
            return _t(
                f"⚠️ No **{nationality_filter}** players match these criteria in "
                f"{league_name}. Try widening the age range, removing the "
                "position filter, or picking another league.",
                f"⚠️ Aucun joueur **{nationality_filter}** ne correspond à ces "
                f"critères en {league_name}. Essayez d'élargir la tranche d'âge, "
                "de retirer le filtre de poste, ou de choisir une autre ligue.",
                language,
            )
        return _t(
            "⚠️ No players match these criteria. Try widening the age range, "
            "removing the position filter, or picking another league.",
            "⚠️ Aucun joueur ne correspond à ces critères. Essayez d'élargir la "
            "tranche d'âge, de retirer le filtre de poste, ou de choisir une autre ligue.",
            language,
        )

    # ---- 3. Grade every candidate ----
    results: list[dict] = []
    for p, pm, pe in candidates:
        per90 = {k: v for k, v in pm.items() if k != "Minutes"}
        pos = _get_pool_position(p)
        if pos != "Goalkeeper":
            for m in GK_ONLY_METRICS:
                per90.pop(m, None)
        pcts = _pct_from_arrays(per90, arrays)

        scout_df = pd.DataFrame(
            {"Per90": [round(per90.get(m, 0.0), 3) for m in pcts.index],
             "Percentile": [pcts[m] for m in pcts.index]},
            index=list(pcts.index),
        )
        info = p.get("player") or {}
        age = info.get("age")
        hint = role_hint or (pos if pos else None)
        bd = compute_grade(
            scout_df, role_hint=hint,
            minutes=int(pm.get("Minutes", 0)),
            league=league_name, age=age,
        )

        strengths = [
            (m, float(pcts[m])) for m in pcts.sort_values(ascending=False).index[:3]
            if pcts[m] >= 70.0
        ]
        goals_total = int((pe.get("goals") or {}).get("total") or 0)
        assists_total = int((pe.get("goals") or {}).get("assists") or 0)
        results.append({
            "name": info.get("name", "Unknown"),
            "team": (pe.get("team") or {}).get("name", "—"),
            "age": age,
            "position": pos or "—",
            "minutes": int(pm.get("Minutes", 0)),
            "score": bd.final_score,
            "strengths": strengths,
            "goals_total": goals_total,
            "assists_total": assists_total,
        })

    if rank_by == "goals":
        # leaderboard: total goals first, per-90 rate as tiebreak
        results.sort(key=lambda r: (r["goals_total"], r["minutes"] and
                                    r["goals_total"] / r["minutes"]), reverse=True)
    elif rank_by == "assists":
        results.sort(key=lambda r: (r["assists_total"], r["minutes"] and
                                    r["assists_total"] / r["minutes"]), reverse=True)
    else:
        results.sort(key=lambda r: r["score"], reverse=True)
    top = results[:top_n]
    pipeline_log.log(
        f"[discover] Top match: {top[0]['name']} ({top[0]['score']:.1f}/100)"
        if top else "[discover] No candidates found",
        level="success" if top else "warning",
    )

    # ---- 4. Markdown ----
    age_txt = f" (U{max_age})" if max_age is not None else ""
    club_display = matched_team or club_filter
    scope_txt = f" at {club_display}" if club_display else f" in {league_name}"
    scope_txt_fr = f" à {club_display}" if club_display else f" en {league_name}"

    if rank_by == "goals":
        title = _t(
            f"### ⚽ Top Scorers{scope_txt}{age_txt}",
            f"### ⚽ Classement des buteurs{scope_txt_fr}{age_txt}",
            language,
        )
        subtitle = _t(
            f"_Top {len(top)} ranked by total goals among {len(eligible_metrics)} eligible "
            f"players ({league_name}, {season}-{season + 1})._",
            f"_Top {len(top)} classés par buts totaux parmi {len(eligible_metrics)} "
            f"joueurs éligibles ({league_name}, {season}-{season + 1})._",
            language,
        )
    elif rank_by == "assists":
        title = _t(
            f"### 🎯 Top Assists{scope_txt}{age_txt}",
            f"### 🎯 Classement des passeurs{scope_txt_fr}{age_txt}",
            language,
        )
        subtitle = _t(
            f"_Top {len(top)} ranked by total assists among {len(eligible_metrics)} eligible "
            f"players ({league_name}, {season}-{season + 1})._",
            f"_Top {len(top)} classés par passes décisives totales parmi {len(eligible_metrics)} "
            f"joueurs éligibles ({league_name}, {season}-{season + 1})._",
            language,
        )
    else:
        role_txt = role_label or _t("players", "joueurs", language)
        title = _t(
            f"### 🌟 Discovery — Best {role_txt}{scope_txt}{age_txt}",
            f"### 🌟 Découverte — Meilleurs {role_txt}{scope_txt_fr}{age_txt}",
            language,
        )
        subtitle = _t(
            f"_Top {len(top)} ranked by role-fit grade against {len(eligible_metrics)} eligible "
            f"players ({league_name}, {season}-{season + 1})._",
            f"_Top {len(top)} classés par grade d'adéquation au poste parmi {len(eligible_metrics)} "
            f"joueurs éligibles ({league_name}, {season}-{season + 1})._",
            language,
        )
    default_note = ""
    if league_defaulted:
        default_note = "\n" + _t(
            "_No league specified — defaulting to the Premier League._",
            "_Aucune ligue spécifiée — défaut : Premier League._",
            language,
        ) + "\n"
    if min_minutes is not None:
        default_note += "\n" + _t(
            f"_Minimum minutes played: {min_minutes}._",
            f"_Minutes minimum jouées : {min_minutes}._",
            language,
        ) + "\n"
    if nationality_filter:
        default_note += "\n" + _t(
            f"_Nationality filter: {nationality_filter} — every listed player is of {nationality_filter} nationality._",
            f"_Filtre de nationalité : {nationality_filter} — tous les joueurs listés sont de nationalité {nationality_filter}._",
            language,
        ) + "\n"

    if rank_by:
        metric_label = _t("Goals", "Buts", language) if rank_by == "goals" \
            else _t("Assists", "Passes D.", language)
        rank_col = f"| {metric_label} "
        sep_row = "|---|---|---|---|---:|---:|---:|---:|---|"

        def rank_total(r: dict) -> int:
            return r["goals_total"] if rank_by == "goals" else r["assists_total"]
    else:
        rank_col = ""
        sep_row = "|---|---|---|---|---:|---:|---:|---|"
    header_row = (
        f"| # | {_t('Player', 'Joueur', language)} "
        f"| {_t('Club', 'Club', language)} "
        f"| {_t('Position', 'Poste', language)} "
        f"| {_t('Age', 'Âge', language)} "
        f"| {_t('Minutes', 'Minutes', language)} "
        f"{rank_col}"
        f"| {_t('Grade', 'Grade', language)} "
        f"| {_t('Standout metrics', 'Métriques clés', language)} |"
    )
    rows = []
    for i, r in enumerate(top, 1):
        age_str = str(r["age"]) if r["age"] else "—"
        strengths_md = " · ".join(f"{m} ({v:.0f}p)" for m, v in r["strengths"]) or "—"
        total_cell = f"**{rank_total(r)}** | " if rank_by else ""
        rows.append(
            f"| {i} | **{r['name']}** | {r['team']} | {r['position']} "
            f"| {age_str} | {r['minutes']} | {total_cell}{r['score']:.1f}/100 | {strengths_md} |"
        )
    table_md = "\n".join([header_row, sep_row] + rows)

    footer = _t(
        "\n_Ask **Analyze <player>** for a full report on any shortlisted player._",
        "\n_Demandez **Analyser <joueur>** pour un rapport complet sur un joueur de la liste._",
        language,
    )

    return (
        f"{title}\n\n"
        f"{subtitle}\n{default_note}"
        f"\n{table_md}\n"
        f"{footer}"
    )


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def discover_players(
    criteria: dict,
    language: str = "English",
    user_query: str = "",
    show_photo: bool = True,
) -> str:
    """
    Rank a league pool against criteria {position, league, max_age, top_n}
    and return the top-N shortlist as markdown.  Deterministic — no LLM call.
    """
    try:
        criteria = criteria or {}
        position_raw = criteria.get("position")
        league_raw   = criteria.get("league")
        club_raw     = criteria.get("club")
        max_age      = _coerce_max_age(criteria.get("max_age"))
        top_n        = _coerce_top_n(criteria.get("top_n"))
        rank_by      = _resolve_rank_by(criteria.get("rank_by"))
        min_minutes  = _coerce_min_minutes(criteria.get("min_minutes"))
        nationality  = _coerce_nationality(criteria.get("nationality"))

        group_filter, role_hint, role_label = resolve_position(position_raw)
        league_id, league_name, league_defaulted = resolve_league(league_raw)
        club_canonical: Optional[str] = None

        # A club query without a league: resolve the league from the club
        # (resolve_league(None) returns the default league, so detect the
        # "no league given" case via the defaulted flag)
        if league_defaulted and club_raw:
            resolved_club = resolve_club(club_raw)
            if resolved_club:
                league_id, league_name, club_canonical = resolved_club
                league_defaulted = False
                pipeline_log.log(f"[discover] Club '{club_raw}' → {league_name}", level="success")
            else:
                supported = ", ".join(sorted({name for _, name in LEAGUE_ALIASES.values()}))
                pipeline_log.log(f"[discover] Unknown club (no league given): '{club_raw}'", level="warning")
                return _t(
                    f"⚠️ I couldn't map **{club_raw}** to a league. Name the league "
                    f"explicitly (e.g. _best midfielders of {club_raw} in Ligue 1_). "
                    f"Supported leagues: {supported}.",
                    f"⚠️ Je n'ai pas pu associer **{club_raw}** à une ligue. Précisez la "
                    f"ligue (ex. : _meilleurs milieux de {club_raw} en Ligue 1_). "
                    f"Ligues prises en charge : {supported}.",
                    language,
                )
        # Canonical club name improves matching even when the league is known
        if club_raw and club_canonical is None:
            rc = resolve_club(club_raw)
            if rc:
                club_canonical = rc[2]

        # ---- 0. Big-5 combined scope (multi-league leaderboards) ----
        # A nationality query with no league is cross-league by nature —
        # default it to the Big-5 scope instead of the default league.
        if nationality and league_defaulted and not club_raw:
            league_raw = "big 5"
            league_id, league_name, league_defaulted = resolve_league(league_raw)
            pipeline_log.log(
                f"[discover] Nationality query without league → Big-5 scope")
        if is_big5_scope(league_raw):
            league_name = BIG5_LABEL
            season = current_season()
            pool: list[dict] = []
            for lid in BIG5_LEAGUE_IDS:
                pipeline_log.log(f"[discover] Fetching Big-5 pool (league id={lid})…")
                pool.extend(get_league_players(lid, season, max_pages=POOL_MAX_PAGES))
            if not pool:
                raise RuntimeError(f"No pool data available for {BIG5_LABEL}.")
            pipeline_log.log(
                f"[discover] Big-5 combined pool: {len(pool)} players", level="success")
            return _discover_core(
                pool, league_name, season,
                group_filter=group_filter, role_hint=role_hint, role_label=role_label,
                max_age=max_age, top_n=top_n, language=language,
                league_defaulted=False, rank_by=rank_by, min_minutes=min_minutes,
                nationality_filter=nationality,
            )

        if league_id is None:
            supported = ", ".join(sorted({name for _, name in LEAGUE_ALIASES.values()}))
            pipeline_log.log(f"[discover] Unknown league: '{league_raw}'", level="warning")
            return _t(
                f"⚠️ I don't cover **{league_raw}** yet. Supported leagues: {supported}.",
                f"⚠️ Je ne couvre pas encore **{league_raw}**. Ligues prises en charge : {supported}.",
                language,
            )

        # ---- 1. Fetch pool with season fallback (free plans cap older seasons) ----
        season = current_season()
        pool: list[dict] = []
        for s in (season, season - 1, season - 2):
            pipeline_log.log(f"[discover] Fetching pool: {league_name} (season {s})…")
            pool = get_league_players(league_id, s, max_pages=POOL_MAX_PAGES)
            if pool:
                season = s
                break
        if not pool:
            raise RuntimeError(f"No pool data available for {league_name}.")
        pipeline_log.log(f"[discover] Pool size: {len(pool)} players", level="success")

        return _discover_core(
            pool, league_name, season,
            group_filter=group_filter, role_hint=role_hint, role_label=role_label,
            max_age=max_age, top_n=top_n, language=language,
            league_defaulted=league_defaulted,
            club_filter=club_raw, club_canonical=club_canonical,
            rank_by=rank_by, min_minutes=min_minutes,
            nationality_filter=nationality,
        )

    except Exception as e:
        pipeline_log.log(f"[discover] Unhandled error: {e}", level="error")
        return f"⚠️ Discovery failed: {e}"
