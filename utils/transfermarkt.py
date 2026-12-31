# utils/transfermarkt.py
#
# Transfermarkt market-value enrichment.  No official API exists — this
# uses the undocumented JSON graph endpoint (full value history) and the
# public search page (name -> TM player id).  Every call is cached (24h,
# values move at most monthly) and every failure is fail-soft: the
# enrichment returns None and the pipeline never blocks on it.

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
import unicodedata
from pathlib import Path

import requests

try:
    import requests_cache as _rc
    from utils.sqlite_cache_threadsafety import apply as _sqlite_ts_apply
    _sqlite_ts_apply()
    _CACHE_DIR = Path(__file__).parent.parent / ".cache"
    _CACHE_DIR.mkdir(exist_ok=True)
    _session: requests.Session = _rc.CachedSession(
        cache_name=str(_CACHE_DIR / "transfermarkt"),
        backend="sqlite",
        expire_after=24 * 3600,
        allowable_codes=[200],
        stale_if_error=True,
    )
except Exception:
    _session = requests.Session()

_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
       "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36")
_SEARCH_URL = ("https://www.transfermarkt.com/schnellsuche/ergebnis/"
               "schnellsuche?query={q}")
_GRAPH_URL = ("https://www.transfermarkt.com/ceapi/marketValueDevelopment/"
              "graph/{tm_id}")

# Persistent API-football id -> Transfermarkt id mapping (search once
# per player, ever).  Lives in .data/ next to the other app databases.
_DB_PATH = Path(__file__).parent.parent / ".data" / "transfermarkt.db"


def _db() -> sqlite3.Connection:
    _DB_PATH.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(_DB_PATH)
    con.execute(
        "CREATE TABLE IF NOT EXISTS tm_map ("
        "af_id INTEGER PRIMARY KEY, tm_id INTEGER NOT NULL, "
        "name TEXT, resolved_at REAL)")
    con.commit()
    return con


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


def _fmt_eur(value: float) -> str:
    if value >= 1_000_000:
        n = value / 1_000_000
        return f"€{n:.1f}M".replace(".0M", "M")
    if value >= 1_000:
        return f"€{value / 1_000:.0f}K"
    return f"€{value:.0f}"


def _parse_search_results(html: str) -> list[tuple[str, int]]:
    """(name, tm_id) pairs from the search page, in result order."""
    hits: list[tuple[str, int]] = []
    seen: set[int] = set()
    for m in re.finditer(
            r'title="([^"]+)"[^>]*href="[^"]*?/profil/spieler/(\d+)"', html):
        name, tm_id = m.group(1).strip(), int(m.group(2))
        if tm_id not in seen:
            seen.add(tm_id)
            hits.append((name, tm_id))
    return hits


# Transfermarkt is a scraping target: burst requests (a 10-player lookup
# fans out to a search + a graph fetch each) get throttled with block
# pages that parse to zero hits — which must never be treated as "player
# absent", let alone cached as known-absent.
_TM_MIN_INTERVAL = float(os.getenv("ORIKTA_TM_MIN_INTERVAL", "1.0"))
_tm_pace_lock = threading.Lock()
_tm_next_slot = 0.0
_BLOCK_MARKERS = ("captcha", "attention required", "access denied",
                  "unusual traffic", "request blocked")


def _tm_pace() -> None:
    """Sleep until the reserved slot opens (no reservation).  Slots are
    reserved by _tm_reserve() after a live request; cached responses never
    wait, so warm lookups stay instant under concurrency."""
    if _tm_next_slot > (now := time.monotonic()):
        time.sleep(_tm_next_slot - now)


def _tm_reserve() -> None:
    global _tm_next_slot
    with _tm_pace_lock:
        _tm_next_slot = max(time.monotonic(), _tm_next_slot) + _TM_MIN_INTERVAL


def _tm_get(url: str, timeout: int = 15) -> requests.Response:
    """Paced GET with one retry on transient blocks (429/403/5xx or a
    block-page body).  Raises requests.RequestException after retries —
    callers treat that as 'unknown, try again later', never as absent."""
    for attempt in range(2):
        _tm_pace()
        r = _session.get(url, headers={"User-Agent": _UA}, timeout=timeout)
        if not getattr(r, "from_cache", False):
            _tm_reserve()
        body = r.text.lower()
        blocked = (r.status_code in (403, 429)
                   or r.status_code >= 500
                   or any(m in body for m in _BLOCK_MARKERS))
        if not blocked:
            return r
        if attempt == 0:
            time.sleep(3.0 * (attempt + 1))
    return r


def _pick_hit(hits: list[tuple[str, int]], full_name: str) -> int | None:
    """Prefer a hit whose normalized name contains the query's surname
    (or vice versa); fall back to the first hit."""
    if not hits:
        return None
    tokens = [t for t in _norm(full_name).split() if len(t) >= 3]
    for name, tm_id in hits:
        n = _norm(name)
        if any(t in n for t in tokens):
            return tm_id
    return hits[0][1]


def search_name(player_info: dict) -> str:
    """Best name for the TM search.  API-football's display name is often
    abbreviated ('N. Pays') — the search needs firstname + lastname."""
    info = player_info or {}
    full = " ".join(p for p in (info.get("firstname"), info.get("lastname"))
                    if p).strip()
    return full or info.get("name") or ""


def _search_queries(full_name: str) -> list[str]:
    """Progressively shorter queries — TM's search fails on long compound
    names ('Jovany Ikanga A Ngele' → 0 hits, 'Jovany Ikanga' → hit)."""
    name = (full_name or "").strip()
    if not name:
        return []
    parts = name.split()
    queries = [name]
    if len(parts) >= 3:
        queries.append(" ".join(parts[:2]))
    # last resort: the most distinctive surname token (never the firstname)
    surname_tokens = [p for p in parts[1:] if len(p) >= 4]
    if surname_tokens:
        queries.append(max(surname_tokens, key=len))
    return list(dict.fromkeys(queries))


def resolve_tm_id(af_id: int | None, full_name: str) -> int | None:
    """Transfermarkt id for an API-football player (cached in .data/).
    Known-absent players are cached as -1 so the search runs once, ever —
    but ONLY after a healthy search page (HTTP 200, no block markers)
    returned no hits.  A throttled or blocked search returns None
    UNCACHED: 'unknown' must heal on the next call, not fossilize."""
    if af_id is not None:
        con = _db()
        row = con.execute(
            "SELECT tm_id FROM tm_map WHERE af_id = ?", (af_id,)).fetchone()
        con.close()
        if row:
            tm_id = int(row[0])
            return tm_id if tm_id > 0 else None
    tm_id: int | None = None
    healthy = True
    try:
        for q in _search_queries(full_name):
            r = _tm_get(_SEARCH_URL.format(q=q))
            if r.status_code != 200 or any(
                    m in r.text.lower() for m in _BLOCK_MARKERS):
                healthy = False
                break
            hits = _parse_search_results(r.text)
            if hits:
                tm_id = _pick_hit(hits, full_name)
                break
    except Exception:  # fail-soft: any enrichment failure returns None
        return None
    if healthy and tm_id is None and af_id is not None:
        con = _db()
        con.execute(
            "INSERT OR REPLACE INTO tm_map (af_id, tm_id, name, resolved_at) "
            "VALUES (?, ?, ?, ?)",
            (af_id, -1, full_name, time.time()))
        con.commit()
        con.close()
    return tm_id


def market_value_history(tm_id: int) -> list[dict]:
    """Full market-value history: [{date, value_eur, value_str, club, age}]
    oldest first.  [] on any failure."""
    try:
        r = _tm_get(_GRAPH_URL.format(tm_id=tm_id))
        r.raise_for_status()
        rows = r.json().get("list") or []
    except (requests.RequestException, ValueError):
        return []
    out: list[dict] = []
    for row in rows:
        try:
            out.append({
                "date_ms": int(row["x"]),
                "value_eur": float(row["y"]),
                "value_str": row.get("mw", ""),
                "date_str": row.get("datum_mw", ""),
                "club": row.get("verein", ""),
                "age": row.get("age", ""),
            })
        except (KeyError, TypeError, ValueError):
            continue
    return out


def current_market_value(af_id: int | None, full_name: str) -> dict | None:
    """Latest known value: {value_eur, value_str, date_str, club, age}.
    None when the player is unresolvable or has no history — callers
    must treat this as enrichment, never as a pipeline dependency."""
    enr = market_value_enrichment(af_id, full_name)
    return enr and enr["current"]


def market_value_enrichment(af_id: int | None, full_name: str) -> dict | None:
    """Current value + full history in one resolved call:
    {"current": {...}, "history": [...]} or None (fail-soft)."""
    tm_id = resolve_tm_id(af_id, full_name)
    if tm_id is None:
        return None
    history = market_value_history(tm_id)
    if not history:
        return None
    return {"current": history[-1], "history": history}
