# utils/api_football.py
#
# API-football (v3.football.api-sports.io) client.
# All endpoints are cached to minimise daily quota usage: a persistent
# HTTP cache (requests-cache) across restarts, plus an in-process TTL
# memo (_ttl_cache) for hot lookups.

from __future__ import annotations
import os
import threading
import time
from copy import deepcopy
from datetime import date
from pathlib import Path
import requests
from dotenv import load_dotenv

load_dotenv()

_API_KEY = os.getenv("API_FOOTBALL_KEY")
_BASE = "https://v3.football.api-sports.io"

# Persistent HTTP cache — survives Streamlit session restarts and cuts daily
# API quota usage dramatically.  Falls back to a plain Session if the cache
# directory can't be created (e.g. read-only filesystem in some cloud envs).
try:
    import requests_cache as _rc
    from utils.sqlite_cache_threadsafety import apply as _sqlite_ts_apply
    _sqlite_ts_apply()
    _CACHE_DIR = Path(__file__).parent.parent / ".cache"
    _CACHE_DIR.mkdir(exist_ok=True)

    # NOTE: session-level expire_after is a plain TTL — requests-cache 1.2.0
    # supports no callable form.  Error-body handling lives in _get instead.
    _session: requests.Session = _rc.CachedSession(
        cache_name=str(_CACHE_DIR / "api_football"),
        backend="sqlite",
        expire_after=24 * 3600,
        allowable_codes=[200],
        stale_if_error=True,
    )
except Exception:
    _session = requests.Session()

# European and national cup competition IDs.
EUROPEAN_CUP_IDS: set[int] = {
    2,    # UEFA Champions League
    3,    # UEFA Europa League
    848,  # UEFA Europa Conference League
    531,  # UEFA Super Cup
}

NATIONAL_CUP_IDS: set[int] = {
    45,   # FA Cup (England)
    48,   # EFL Cup / Carabao Cup (England)
    66,   # Coupe de France
    81,   # DFB-Pokal (Germany)
    137,  # Coppa Italia
    143,  # Copa del Rey (Spain)
    96,   # Taça de Portugal (Portugal)
    90,   # KNVB Beker (Netherlands)
    146,  # Belgian Cup
    204,  # Turkish Cup
    209,  # Scottish FA Cup
    199,  # Greek Cup
    120,  # Norwegian Cup (NM Cupen)
    114,  # Svenska Cupen
    236,  # Russian Cup
    279,  # Ukrainian Cup
    257,  # US Open Cup
    73,   # Copa do Brasil
    308,  # King Cup (Saudi Arabia)
}

CUP_COMPETITION_IDS: set[int] = EUROPEAN_CUP_IDS | NATIONAL_CUP_IDS

# League IDs used to prefer real-competition stats over cups / lower divisions.
MAJOR_LEAGUE_IDS: set[int] = {
    # Big-5 Europe
    39,   # Premier League (England)
    140,  # La Liga (Spain)
    78,   # Bundesliga (Germany)
    135,  # Serie A (Italy)
    61,   # Ligue 1 (France)
    62,   # Ligue 2 (France) — first-class scope in this app
    # Europe — tier-2 domestic
    40,   # EFL Championship (England)
    79,   # 2. Bundesliga (Germany)
    136,  # Serie B (Italy)
    141,  # Segunda División (Spain)
    95,   # Liga Portugal 2
    # Europe — other top flights
    94,   # Primeira Liga (Portugal)
    88,   # Eredivisie (Netherlands)
    203,  # Süper Lig (Turkey)
    144,  # Jupiler Pro League / Belgian First Division A
    207,  # Scottish Premiership
    197,  # Super League 1 (Greece)
    119,  # Eliteserien (Norway)
    113,  # Allsvenskan (Sweden)
    235,  # Russian Premier League
    283,  # Ukrainian Premier League
    218,  # Austrian Bundesliga
    144,  # Belgian First Division A (Jupiler)
    # Americas
    253,  # MLS (USA)
    262,  # Liga MX (Mexico)
    128,  # Argentine Primera División
    71,   # Brazilian Série A
    239,  # Colombian Primera A
    265,  # Ecuadorian Serie A
    # Middle East
    307,  # Saudi Pro League (Ronaldo, Benzema, Neymar…)
    188,  # Qatar Stars League
    274,  # UAE Pro League
    # Asia & Oceania
    169,  # Chinese Super League
    292,  # K League 1 (South Korea)
}

# ------------------------------------------------------------------ #
# Season helper                                                        #
# ------------------------------------------------------------------ #
def _ttl_cache(ttl: int):
    """Minimal in-process TTL memo (replaces st.cache_data).  Returns a
    deep copy on hits so callers can never mutate the cached value."""
    def _hashable(v):
        if isinstance(v, (list, tuple)):
            return tuple(_hashable(x) for x in v)
        if isinstance(v, dict):
            return tuple(sorted((k, _hashable(val)) for k, val in v.items()))
        return v

    def deco(fn):
        _store: dict = {}

        def wrapper(*args, **kwargs):
            key = (_hashable(args), _hashable(kwargs))
            hit = _store.get(key)
            now = time.monotonic()
            if hit is not None and now - hit[0] < ttl:
                return deepcopy(hit[1])
            result = fn(*args, **kwargs)
            _store[key] = (now, result)
            return deepcopy(result)

        wrapper.__wrapped__ = fn
        return wrapper
    return deco


def current_season() -> int:
    """Return the API-football season year for the current period.
    Seasons are identified by their start year (2024 = 2024-25).
    European seasons start in July/August, so before July we're still
    in the season that started the previous year.
    """
    today = date.today()
    return today.year - 1 if today.month < 7 else today.year

@_ttl_cache(ttl=24 * 3600)
def get_player_seasons(player_id: int, seasons: list[int]) -> dict[int, list[dict]]:
    """Fetch a player's stats for multiple seasons in one call."""
    return {season: get_player_by_id(player_id, season) for season in seasons}

def get_player_comparison(player_id: int) -> dict:
    """Helper to fetch current + last season stats for a player."""
    current = current_season()
    last = current - 1
    return {
        "current": get_player_by_id(player_id, current),
        "last": get_player_by_id(player_id, last),
    }

# ------------------------------------------------------------------ #
# Internal HTTP helper                                                 #
# ------------------------------------------------------------------ #
def _headers() -> dict[str, str]:
    if not _API_KEY:
        raise RuntimeError(
            "Missing API_FOOTBALL_KEY in environment / .env — "
            "add API_FOOTBALL_KEY=<your-key> to .env"
        )
    return {"x-apisports-key": _API_KEY}


_RATE_LIMIT_RETRIES = 4
_RATE_LIMIT_BASE_DELAY = 3.0  # seconds; doubles on each retry

# Minimum spacing between api-football NETWORK calls (cache hits bypass
# this).  A 10-player lookup burst fires a dozen searches in under a
# second and trips the per-minute limit; paced calls stay under it and
# let the cache absorb repeats.  Env-tunable for higher plans.
# Daily quota is the real limit (thousands of calls/day); the floor only
# smooths short bursts so 429s stay rare.  Retry-on-429 in _get is the
# safety net.
_AF_MIN_INTERVAL = float(os.getenv("ORIKTA_AF_MIN_INTERVAL", "0.25"))
_af_pace_lock = threading.Lock()
_af_next_slot = 0.0


def _af_pace() -> None:
    """Sleep until the reserved network-call slot opens (no reservation).

    Reserved by _af_reserve() after a live request; cache hits never touch
    the slot, so cached lookups stay instant even under concurrency."""
    if _af_next_slot > (now := time.monotonic()):
        time.sleep(_af_next_slot - now)


def _af_reserve() -> None:
    """Schedule the next live network call one interval out."""
    global _af_next_slot
    with _af_pace_lock:
        _af_next_slot = max(time.monotonic(), _af_next_slot) + _AF_MIN_INTERVAL


def _rate_limited(data: dict) -> bool:
    """API-football reports throttling as 200 + errors + empty response.

    Only throttling errors count.  Validation errors (e.g. "The Search
    field may only contain alpha-numeric characters") share the same
    response shape — retrying them just burns the backoff budget on a
    deterministic failure (~45s per call)."""
    errors = data.get("errors")
    if not errors or data.get("response"):
        return False
    if isinstance(errors, dict):
        keys = {k.lower() for k in errors}
        return bool(keys & {"ratelimit", "token"}) or any(
            "rate limit" in str(v).lower() for v in errors.values())
    return "rate limit" in str(errors).lower()


def _get(endpoint: str, params: dict, timeout: int = 20,
         cacheable: bool = True, ttl: int = 24 * 3600) -> dict:
    """HTTP GET with automatic retry on 429 Too Many Requests.

    Respects the Retry-After response header when present; otherwise
    uses exponential backoff starting at _RATE_LIMIT_BASE_DELAY seconds.
    Rate-limited bodies (200 + errors, the free-plan flavor) retry the
    same way — they must not surface as empty results.

    `cacheable=False` skips the disk cache entirely.  Cached entries live
    `ttl` seconds (default 24h); name searches use a shorter TTL.
    """
    for attempt in range(_RATE_LIMIT_RETRIES + 1):
        _af_pace()
        resp = _session.get(
            f"{_BASE}/{endpoint}",
            headers=_headers(),
            params=params,
            timeout=timeout,
            expire_after=ttl if cacheable else 0,
        )
        if not getattr(resp, "from_cache", False):
            _af_reserve()
        data = resp.json() if resp.status_code == 200 else {}
        if (resp.status_code == 429 or _rate_limited(data)) \
                and attempt < _RATE_LIMIT_RETRIES:
            retry_after = resp.headers.get("Retry-After")
            delay = float(retry_after) if retry_after else _RATE_LIMIT_BASE_DELAY * (2 ** attempt)
            time.sleep(delay)
            continue
        resp.raise_for_status()
        return data
    resp.raise_for_status()  # exhausted retries — surface the error
    return {}  # unreachable, satisfies type checker


# ------------------------------------------------------------------ #
# Cached API calls                                                     #
# ------------------------------------------------------------------ #
# Leagues scanned when searching by name, ordered by prestige / likelihood.
# All calls are cached, so extra leagues only cost API quota on cold misses.
SEARCH_LEAGUES: list[int] = [
    # Big-5 Europe (most players live here)
    39, 140, 78, 135, 61,
    # Ligue 2 — first-class scope in this app (discover covers it; French
    # queries hit it constantly), not a tier-2 afterthought
    62,
    # Other major European top flights
    94, 88, 203, 144, 207, 197, 113, 119, 235, 283, 218,
    # Saudi Pro League (Ronaldo, Benzema…) + other Middle East
    307, 188, 274,
    # Americas
    253, 262, 128, 71, 239, 265,
    # Asia
    169, 292,
    # European tier-2 (talented youngsters, loan players)
    40, 79, 136, 141, 95,
]

# Disk-cache TTL for name searches: squad data goes stale slowly, but a
# shorter TTL keeps transfer-window drift bounded.  Rate-limited responses
# never reach the cache (_get retries them until healthy or exhausted).
_SEARCH_TTL = 6 * 3600

@_ttl_cache(ttl=12 * 3600)
def _search_in_league(name: str, league_id: int, season: int) -> list[dict]:
    """Name search within a single league/season.  Memoized in-process per
    (name, league, season); disk-cached for _SEARCH_TTL so warm lookups
    skip the pacer entirely.  Rate-limited empty bodies are retried inside
    _get and never cached, so the poison problem that forced cacheable=False
    (a name dead for 24h) cannot recur.

    The query is sanitized: API-football accepts only ASCII letters,
    digits and spaces — accents ("Mbappé") and dots ("E. Haaland") get a
    validation error back.  Surname-only variants match the abbreviated
    stored names ("K. Mbappé")."""
    data = _get("players", {"search": _search_term(name),
                            "league": league_id,
                            "season": season}, ttl=_SEARCH_TTL)
    return data.get("response", [])


def _search_term(name: str) -> str:
    """API-search-safe term: ASCII letters, digits and single spaces."""
    import re
    import unicodedata
    s = unicodedata.normalize("NFKD", name)
    s = s.encode("ASCII", "ignore").decode()
    return " ".join(re.findall(r"[A-Za-z0-9]+", s)).strip()

def _normalize_name(s: str) -> str:
    """Lowercase, strip accents and apostrophes for fuzzy comparison."""
    import unicodedata
    s = s.lower().strip()
    s = s.replace("'", "").replace("’", "").replace("`", "")
    return unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode()


def _search_variants(name: str) -> list[str]:
    """Generate search variants to handle API-football's abbreviated name format.

    API-football stores players as "O. Dembélé" (initial + last name), so a
    full first+last query like "ousmane dembélé" never matches.  We try:
      1. The original string ("Rayan Cherki", "Bellingham")
      2. Last name only ("Cherki") — most reliable single-token search
      3. First name only — useful when last name is ambiguous
      4. Accent-stripped last name ("dembele")
      5. Accent-stripped full name ("ousmane dembele")
    """
    import unicodedata

    def _strip(s: str) -> str:
        return unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode().strip()

    parts  = name.strip().split()
    last   = parts[-1] if parts else name
    first  = parts[0] if len(parts) > 1 else ""
    last_stripped  = _strip(last)
    full_stripped  = _strip(name)
    first_stripped = _strip(first) if first else ""

    seen, variants = set(), []
    # Abbreviated queries ("E. Haaland") NEVER match — API-football only
    # prefix-matches its abbreviated stored names, and the initial form
    # matches nothing.  Searching the surname first saves a full sweep of
    # 33 leagues against a doomed variant (~quota minute on the free plan).
    if first.endswith("."):
        ordered = [last, last_stripped, name, first, full_stripped, first_stripped]
    else:
        # Try full name first, then first name (more distinctive than last for
        # players with common surnames like Davies, Silva, Müller), then last name.
        ordered = [name, first, last, full_stripped, first_stripped, last_stripped]
    for v in ordered:
        v = v.strip()
        if v and v not in seen:
            seen.add(v)
            variants.append(v)
    return variants


def _query_initials(q_norm: str) -> set[str]:
    """Single-letter query tokens — first-name initials ('d. doue' → {'d'})."""
    return {t for t in q_norm.replace(".", " ").split() if len(t) == 1}


def _name_score(result: dict, query: str) -> int:
    """Score (0–5) how well a search result matches the queried player name.

    5  exact match on combined first+last or display name
    4  both first name AND last name words individually appear in the query
       (a query initial like "D. Doué" must match the result's first name)
    3  display name fully contained in query or vice-versa
    2  query equals the last or first name alone
    1  at least one query word (>2 chars) appears anywhere in the name fields
    0  no overlap
    """
    p      = result.get("player") or {}
    q_norm = _normalize_name(query)
    q_parts = [w for w in q_norm.split() if len(w) > 2]
    initials = _query_initials(q_norm)

    full     = _normalize_name(p.get("name")      or "")
    first    = _normalize_name(p.get("firstname")  or "")
    last     = _normalize_name(p.get("lastname")   or "")
    combined = f"{first} {last}".strip()

    if q_norm in (full, combined):
        return 5
    # All query words appear somewhere in the player's full name — handles
    # compound surnames like "Boyle Davies" when query is "Alphonso Davies".
    # A query initial must match the result's first name, otherwise this is
    # a same-surname different-player match ("G. Doué" vs "D. Doué").
    if q_parts and first and last and all(qp in combined for qp in q_parts):
        if not initials or first[:1] in initials:
            return 4
        return 1
    # Guard the "X in q_norm" directions: a single-word token ("Rayan") must not
    # spuriously match as a prefix of a multi-word query ("Rayan Cherki").
    _full_multi = len(full.split()) > 1
    _comb_multi = len(combined.split()) > 1
    if (
        (q_norm in full)
        or (_full_multi and full in q_norm)
        or (q_norm in combined)
        or (_comb_multi and combined in q_norm)
    ):
        return 3
    if q_norm in (last, first):
        return 2
    if q_parts and any(w in full or w in first or w in last for w in q_parts):
        return 1
    return 0


def search_player(name: str, season: int | None = None) -> list[dict]:
    """Search for a player by name across major leagues.

    The free plan requires a league+season context for name searches.
    Tries multiple name variants (full name, last name, accent-stripped)
    before moving to the next league.  All calls are cached individually.

    For multi-word queries a result set is only committed when the best
    candidate scores ≥ 3 (both first+last name matched, or display name
    overlap), preventing common-surname false positives like returning
    "Ben Davies" when "Alphonso Davies" is requested.  When no strong
    match exists anywhere, a multi-word query returns [] — a weak
    fallback would be a WRONG player ("Amine Gouri" → "Lamine Yamal"
    via 'amine' ⊂ 'lamine'), and no player is strictly better than the
    wrong player.  Single-word queries keep the weak fallback: one token
    is inherently ambiguous, best overlap is the best guess.
    """
    if season is None:
        season = current_season()

    q_parts = _normalize_name(name).split()
    commit_threshold = 3 if len(q_parts) >= 2 else 1

    fallback: list[dict] = []
    variants = _search_variants(name)

    # League-outer loop: each league gets one pass over the name variants,
    # so a match in an early league costs at most one variant sweep — the
    # variant-outer order burned up to 33 league calls per DOOMED variant
    # (an unmatched full name sweeps every league before the surname
    # variant is ever tried), which on a paced free-plan budget meant
    # minutes per unknown name.
    for league_id in SEARCH_LEAGUES:
        for search_name in variants:
            results = _search_in_league(search_name, league_id, season)
            if not results:
                continue
            best = pick_best_player(results, name)
            if best is None:
                continue
            score = _name_score(best, name)
            if score >= commit_threshold:
                return results
            if not fallback:
                fallback = results

    if len(q_parts) >= 2:
        return []
    return fallback


@_ttl_cache(ttl=24 * 3600)
def get_player_by_id(player_id: int, season: int) -> list[dict]:
    """Fetch a player's full stats for a specific season by player ID."""
    data = _get("players", {"id": player_id, "season": season})
    return data.get("response", [])


@_ttl_cache(ttl=24 * 3600)
def get_league_players(league_id: int, season: int, max_pages: int = 5) -> list[dict]:
    """Fetch up to `max_pages` pages of players from a league.
    Each page contains ~20 players.  Results are cached for 24 h.
    """
    all_players: list[dict] = []
    for page in range(1, max_pages + 1):
        data = _get(
            "players",
            {"league": league_id, "season": season, "page": page},
        )
        players = data.get("response", [])
        if not players:
            break
        all_players.extend(players)
        total_pages = data.get("paging", {}).get("total", page)
        if page >= total_pages:
            break
    return all_players


# ------------------------------------------------------------------ #
# Selection helpers                                                    #
# ------------------------------------------------------------------ #
# The one percentile-pool page limit — shared by every tool so the same
# player gets IDENTICAL percentiles from analyze, compare and grade
# (second external review, item 3).
POOL_MAX_PAGES = 50


def get_league_pool(league_id: int, season: int) -> list[dict]:
    """The shared percentile pool: get_league_players with ONE fixed page
    limit. All tools must fetch their pool through this function — never
    call get_league_players directly with a tool-specific limit."""
    return get_league_players(league_id, season, max_pages=POOL_MAX_PAGES)


def best_stats_entry(player_obj: dict) -> dict | None:
    """Return the statistics entry with the most minutes, preferring
    major-league competitions over cups and lower divisions.
    """
    stats: list[dict] = player_obj.get("statistics", [])
    if not stats:
        return None

    def _sort_key(s: dict) -> tuple[int, int]:
        league_id = (s.get("league") or {}).get("id", 0)
        minutes = (s.get("games") or {}).get("minutes") or 0
        return (1 if league_id in MAJOR_LEAGUE_IDS else 0, int(minutes))

    return max(stats, key=_sort_key)


def pick_best_player(results: list[dict], query: str) -> dict | None:
    """From a list of search results pick the player whose name best
    matches `query` and who has the most minutes played.

    Uses _name_score() for normalised matching so apostrophes/accents
    don't block correct identification ("Ngolo Kante" → "N'Golo Kanté").
    """
    if not results:
        return None

    scored: list[tuple[int, int, dict]] = []
    for r in results:
        score = _name_score(r, query)
        entry = best_stats_entry(r)
        minutes = int((entry.get("games") or {}).get("minutes") or 0) if entry else 0
        scored.append((score, minutes, r))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return scored[0][2] if scored else None
