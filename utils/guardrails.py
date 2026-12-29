# utils/guardrails.py
#
# Deterministic pre-pipeline guardrails — the cheap checks that run before
# the Jev gates and the LLM pipeline:
#
#   length cap      MAX_MESSAGE_CHARS per chat message → 413
#   burst limit     BURST_LIMIT chat requests / minute per identity
#                   (session user or IP) → 429
#   anon trial      ANON_DAILY_LIMIT chat queries / day / IP for
#                   unauthenticated visitors → 429 (product trial)
#
# Plus the access-request queue (name/email/message from visitors who want
# an account — surfaced in the owner's admin dashboard).
#
# All state is in-memory (single uvicorn worker) except access requests
# (SQLite).  Tripwires log via the `orikta.guard` logger → journald on the
# server — the "someone is abusing this" signal.

from __future__ import annotations
import logging
import os
import re
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

logger = logging.getLogger("orikta.guard")

MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", "2000"))
BURST_LIMIT = int(os.getenv("BURST_LIMIT", "10"))            # per minute
BURST_WINDOW = 60
ANON_DAILY_LIMIT = int(os.getenv("ANON_DAILY_LIMIT", "5"))   # per IP per day

# ------------------------------------------------------------------ #
# Length cap                                                          #
# ------------------------------------------------------------------ #
def check_length(message: str) -> tuple[bool, int]:
    """(ok, length). Over-cap messages are rejected before anything else."""
    n = len(message or "")
    return n <= MAX_MESSAGE_CHARS, n


# ------------------------------------------------------------------ #
# Sliding-window burst limiter                                         #
# ------------------------------------------------------------------ #
_burst: dict[str, deque] = defaultdict(deque)


def allow_burst(key: str, limit: int = BURST_LIMIT,
                window: int = BURST_WINDOW) -> bool:
    """True when `key` is under `limit` requests in the last `window` s."""
    now = time.monotonic()
    q = _burst[key]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


def burst_usage(key: str, window: int = BURST_WINDOW) -> int:
    now = time.monotonic()
    q = _burst[key]
    while q and now - q[0] > window:
        q.popleft()
    return len(q)


# ------------------------------------------------------------------ #
# Anonymous daily trial quota                                         #
# ------------------------------------------------------------------ #
_anon_day: dict[str, tuple[str, int]] = {}   # ip → (UTC date, count)


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def anon_remaining(ip: str) -> int:
    day, count = _anon_day.get(ip, (_today(), 0))
    if day != _today():
        return ANON_DAILY_LIMIT
    return max(0, ANON_DAILY_LIMIT - count)


def consume_anon(ip: str) -> bool:
    """Try to consume one trial query for `ip`. False = quota exhausted."""
    today = _today()
    day, count = _anon_day.get(ip, (today, 0))
    if day != today:
        day, count = today, 0
    if count >= ANON_DAILY_LIMIT:
        return False
    _anon_day[ip] = (day, count + 1)
    return True


# ------------------------------------------------------------------ #
# Access-request queue (SQLite)                                       #
# ------------------------------------------------------------------ #
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def valid_access_request(name: str, email: str, message: str) -> str | None:
    """Return an error string when invalid, None when OK."""
    name = (name or "").strip()
    email = (email or "").strip()
    if not (1 <= len(name) <= 100):
        return "Name must be 1-100 characters"
    if not (3 <= len(email) <= 254) or not _EMAIL_RE.match(email):
        return "Invalid email address"
    if len(message or "") > 500:
        return "Message must be at most 500 characters"
    return None


def _ardb_path():
    import sqlite3
    from pathlib import Path
    override = os.getenv("ORIKTA_ACCESS_DB")
    if override:
        return Path(override)
    return Path(__file__).parent.parent / ".data" / "access_requests.db"


def record_access_request(name: str, email: str, message: str,
                          ip: str = "") -> int | None:
    """Store one access request. Returns the id, or None on failure."""
    import sqlite3
    try:
        path = _ardb_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS access_requests ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " ts TEXT NOT NULL,"
                " name TEXT NOT NULL,"
                " email TEXT NOT NULL,"
                " message TEXT,"
                " ip TEXT)")
            cur = conn.execute(
                "INSERT INTO access_requests (ts, name, email, message, ip)"
                " VALUES (?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 name.strip()[:100], email.strip()[:254],
                 (message or "").strip()[:500] or None, ip))
            return cur.lastrowid
    except Exception as e:
        logger.warning("access request store failed: %s", e)
        return None


def list_access_requests(limit: int = 100) -> list[dict]:
    import sqlite3
    try:
        with sqlite3.connect(_ardb_path()) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, ts, name, email, message, ip FROM access_requests"
                " ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def delete_access_request(request_id: int) -> bool:
    import sqlite3
    try:
        with sqlite3.connect(_ardb_path()) as conn:
            cur = conn.execute(
                "DELETE FROM access_requests WHERE id = ?", (request_id,))
            return cur.rowcount > 0
    except Exception:
        return False


def reset_for_tests() -> None:
    """Clear in-memory state (test isolation)."""
    _burst.clear()
    _anon_day.clear()
