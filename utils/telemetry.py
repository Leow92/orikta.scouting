# utils/telemetry.py
#
# Usage telemetry: one SQLite store (.data/telemetry.db) recording every
# LLM call (kind, model, tokens, latency, user) and every query (gate
# decisions, exit reason, total latency).  Powers the owner-only admin
# dashboard (GET /api/admin/telemetry).
#
# Observability only — every method fails silent, exactly like traces:
# a broken telemetry write must never break a scouting query.

from __future__ import annotations
import json
import os
import sqlite3
import time
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path

_current_user: ContextVar[str] = ContextVar("telemetry_user", default="unknown")


def set_current_user(user: str | None) -> None:
    """Tag the current request's user (called once per chat worker)."""
    _current_user.set(user or "unknown")


def current_user() -> str:
    return _current_user.get()


def _db_path() -> Path:
    override = os.getenv("ORIKTA_TELEMETRY_DB")
    if override:
        return Path(override)
    return Path(__file__).parent.parent / ".data" / "telemetry.db"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path(), timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def _init(conn: sqlite3.Connection) -> None:
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS llm_calls(
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      ts TEXT NOT NULL,
      user TEXT NOT NULL,
      kind TEXT NOT NULL,
      model TEXT NOT NULL,
      prompt_tokens INTEGER,
      completion_tokens INTEGER,
      latency_ms REAL
    );
    CREATE INDEX IF NOT EXISTS idx_llm_ts ON llm_calls(ts);
    CREATE TABLE IF NOT EXISTS queries(
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      ts TEXT NOT NULL,
      user TEXT NOT NULL,
      query TEXT NOT NULL,
      gates_fired TEXT NOT NULL DEFAULT '',
      exit_reason TEXT,
      total_latency_ms REAL
    );
    CREATE INDEX IF NOT EXISTS idx_q_ts ON queries(ts);
    """)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_llm_call(kind: str, model: str, prompt_tokens: int | None,
                    completion_tokens: int | None, latency_ms: float) -> None:
    """One LLM API call. Never raises."""
    try:
        with _conn() as conn:
            _init(conn)
            conn.execute(
                "INSERT INTO llm_calls(ts, user, kind, model, prompt_tokens,"
                " completion_tokens, latency_ms) VALUES(?,?,?,?,?,?,?)",
                (_now(), current_user(), kind, model, prompt_tokens,
                 completion_tokens, round(latency_ms, 1)),
            )
    except Exception:
        pass


def record_query(query: str, gates_fired: str = "", exit_reason: str = "done",
                 total_latency_ms: float = 0.0) -> None:
    """One chat query, blocked or answered. Never raises."""
    try:
        with _conn() as conn:
            _init(conn)
            conn.execute(
                "INSERT INTO queries(ts, user, query, gates_fired,"
                " exit_reason, total_latency_ms) VALUES(?,?,?,?,?,?)",
                (_now(), current_user(), (query or "")[:300], gates_fired,
                 exit_reason, round(total_latency_ms, 1)),
            )
    except Exception:
        pass


# ------------------------------------------------------------------ #
# Public aggregates for the /about page                               #
# ------------------------------------------------------------------ #

def public_stats() -> dict:
    """All-time, non-sensitive aggregates for the public about page:
    query count, average latency, days in production. No user data, no
    query texts, no token counts. Never raises."""
    try:
        with _conn() as conn:
            _init(conn)
            row = conn.execute(
                "SELECT COUNT(*) n, AVG(total_latency_ms) lat,"
                " MIN(ts) first FROM queries").fetchone()
            first = row["first"]
            days_up = 1
            if first:
                try:
                    d0 = datetime.fromisoformat(first)
                    days_up = max(1, (datetime.now(timezone.utc) - d0).days + 1)
                except ValueError:
                    pass
            return {
                "queries_served": row["n"] or 0,
                "avg_latency_ms": round(row["lat"] or 0, 1),
                "days_in_production": days_up,
            }
    except Exception:
        return {"queries_served": 0, "avg_latency_ms": 0.0,
                "days_in_production": 0}


# ------------------------------------------------------------------ #
# Aggregates for the admin dashboard                                  #
# ------------------------------------------------------------------ #

def aggregates(days: int = 7) -> dict:
    """Everything the dashboard needs, computed in SQL. Never raises —
    an unreadable store returns empty aggregates."""
    days = max(1, min(int(days or 7), 90))
    try:
        with _conn() as conn:
            _init(conn)
            since = (datetime.now(timezone.utc) - timedelta(days=days)
                     ).isoformat(timespec="seconds")
            out: dict = {"days": days, "since": since}

            row = conn.execute(
                "SELECT COUNT(*) n, SUM(prompt_tokens) pt,"
                " SUM(completion_tokens) ct, AVG(latency_ms) lat"
                " FROM llm_calls WHERE ts >= ?", (since,)).fetchone()
            out["llm_calls"] = {
                "count": row["n"] or 0,
                "prompt_tokens": row["pt"] or 0,
                "completion_tokens": row["ct"] or 0,
                "avg_latency_ms": round(row["lat"] or 0, 1),
            }

            row = conn.execute(
                "SELECT COUNT(*) n, AVG(total_latency_ms) lat"
                " FROM queries WHERE ts >= ?", (since,)).fetchone()
            out["queries"] = {
                "count": row["n"] or 0,
                "avg_latency_ms": round(row["lat"] or 0, 1),
            }

            out["per_day"] = [
                {"date": r["d"], "queries": r["q"],
                 "prompt_tokens": r["pt"] or 0, "completion_tokens": r["ct"] or 0}
                for r in conn.execute(
                    "SELECT substr(ts, 1, 10) d, COUNT(*) q,"
                    " SUM(prompt_tokens) pt, SUM(completion_tokens) ct"
                    " FROM llm_calls WHERE ts >= ? GROUP BY d ORDER BY d",
                    (since,))
            ]
            # queries per day come from the queries table (gate-blocked
            # queries make no LLM calls, so they'd vanish from per_day)
            qdays = {r["d"]: r["q"] for r in conn.execute(
                "SELECT substr(ts, 1, 10) d, COUNT(*) q"
                " FROM queries WHERE ts >= ? GROUP BY d", (since,))}
            for row_ in out["per_day"]:
                row_["queries"] = qdays.get(row_["date"], 0)
            for d, q in qdays.items():
                if not any(r["date"] == d for r in out["per_day"]):
                    out["per_day"].append(
                        {"date": d, "queries": q,
                         "prompt_tokens": 0, "completion_tokens": 0})
            out["per_day"].sort(key=lambda r: r["date"])

            out["per_user"] = [
                {"user": r["user"], "queries": r["q"], "llm_calls": r["c"],
                 "prompt_tokens": r["pt"] or 0, "completion_tokens": r["ct"] or 0}
                for r in conn.execute(
                    "SELECT q.user user, COUNT(DISTINCT q.id) q,"
                    " (SELECT COUNT(*) FROM llm_calls l WHERE l.user = q.user"
                    "  AND l.ts >= ?) c,"
                    " (SELECT SUM(prompt_tokens) FROM llm_calls l"
                    "  WHERE l.user = q.user AND l.ts >= ?) pt,"
                    " (SELECT SUM(completion_tokens) FROM llm_calls l"
                    "  WHERE l.user = q.user AND l.ts >= ?) ct"
                    " FROM queries q WHERE q.ts >= ? GROUP BY q.user",
                    (since, since, since, since))
            ]

            out["per_model"] = [
                {"model": r["model"], "calls": r["c"],
                 "prompt_tokens": r["pt"] or 0, "completion_tokens": r["ct"] or 0}
                for r in conn.execute(
                    "SELECT model, COUNT(*) c, SUM(prompt_tokens) pt,"
                    " SUM(completion_tokens) ct FROM llm_calls"
                    " WHERE ts >= ? GROUP BY model ORDER BY pt DESC",
                    (since,))
            ]

            out["per_kind"] = [
                {"kind": r["kind"], "calls": r["c"],
                 "prompt_tokens": r["pt"] or 0, "completion_tokens": r["ct"] or 0}
                for r in conn.execute(
                    "SELECT kind, COUNT(*) c, SUM(prompt_tokens) pt,"
                    " SUM(completion_tokens) ct FROM llm_calls"
                    " WHERE ts >= ? GROUP BY kind ORDER BY pt DESC",
                    (since,))
            ]

            out["gate_fires"] = {
                r["g"]: r["n"] for r in conn.execute(
                    "SELECT gates_fired g, COUNT(*) n FROM queries"
                    " WHERE ts >= ? AND gates_fired != '' GROUP BY g",
                    (since,))
            }

            out["recent_queries"] = [
                {"ts": r["ts"], "user": r["user"], "query": r["query"],
                 "gates_fired": r["gates_fired"],
                 "exit_reason": r["exit_reason"],
                 "total_latency_ms": r["total_latency_ms"]}
                for r in conn.execute(
                    "SELECT ts, user, query, gates_fired, exit_reason,"
                    " total_latency_ms FROM queries"
                    " ORDER BY id DESC LIMIT 25")
            ]
            return out
    except Exception:
        return {"days": days, "error": "telemetry store unavailable"}
