# utils/chat_store.py
#
# Server-side chat history: conversations and their messages, SQLite-backed
# (same pattern as the shortlists store).  The client keeps a conversation
# in memory; this store makes it survive reloads and devices.
#
# Conversations are USER-SCOPED: every row carries the session user that
# created it, and all reads/writes filter by that user — a guest never
# sees the owner's history (and vice versa).
#
# Messages hold the RAW markdown deliverable plus the pipeline logs — the
# rendered payload (answer pills, segments, sources) is recomputed on load
# so old conversations always render with the current code.

from __future__ import annotations
import json
import os
import sqlite3
import time
from pathlib import Path


def _db_path() -> Path:
    override = os.getenv("ORIKTA_CHAT_DB")
    if override:
        return Path(override)
    return Path(__file__).parent.parent / ".data" / "chat_history.db"


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL
                REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            elapsed REAL,
            mode TEXT,
            logs TEXT,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages (conversation_id, id);
        """
    )
    # Migration: pre-user-scoping databases get the column added; existing
    # rows keep user='' until assign_orphans() claims them (server startup).
    cols = {r[1] for r in conn.execute("PRAGMA table_info(conversations)")}
    if "user" not in cols:
        conn.execute(
            "ALTER TABLE conversations ADD COLUMN user TEXT NOT NULL DEFAULT ''")
    return conn


def assign_orphans(user: str) -> int:
    """Claim pre-isolation conversations (user='') for `user`. Idempotent.
    Returns the number of rows claimed."""
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE conversations SET user = ? WHERE user = ''", (user,))
        return cur.rowcount


# ------------------------------------------------------------------ #
# Writes                                                              #
# ------------------------------------------------------------------ #
def create_conversation(title: str, user: str = "") -> int:
    now = time.time()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (user, title, created_at, updated_at)"
            " VALUES (?, ?, ?, ?)",
            (user, title[:80], now, now),
        )
        return cur.lastrowid


def add_message(conversation_id: int, role: str, content: str,
                elapsed: float | None = None, mode: str | None = None,
                logs: list | None = None) -> None:
    now = time.time()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages "
            "(conversation_id, role, content, elapsed, mode, logs, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (conversation_id, role, content, elapsed, mode,
             json.dumps(logs) if logs else None, now),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )


# ------------------------------------------------------------------ #
# Reads                                                               #
# ------------------------------------------------------------------ #
def list_conversations(user: str = "", limit: int = 50) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT c.id, c.title, c.updated_at, "
            "(SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) "
            "FROM conversations c WHERE c.user = ?"
            " ORDER BY c.updated_at DESC LIMIT ?",
            (user, limit),
        ).fetchall()
    return [
        {"id": r[0], "title": r[1], "updated_at": r[2], "message_count": r[3]}
        for r in rows
    ]


def get_conversation(conversation_id: int, user: str = "") -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, title, created_at FROM conversations"
            " WHERE id = ? AND user = ?",
            (conversation_id, user),
        ).fetchone()
        if not row:
            return None
        msgs = conn.execute(
            "SELECT role, content, elapsed, mode, logs FROM messages "
            "WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return {
        "id": row[0],
        "title": row[1],
        "created_at": row[2],
        "messages": [
            {
                "role": m[0],
                "content": m[1],
                "elapsed": m[2],
                "mode": m[3],
                "logs": json.loads(m[4]) if m[4] else [],
            }
            for m in msgs
        ],
    }


def owns_conversation(conversation_id: int, user: str) -> bool:
    """Lightweight ownership check — True iff the conversation exists and
    belongs to `user`. Used by the chat endpoint BEFORE any write: a
    foreign conversation_id must 404, never write (second external
    review, item 2)."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM conversations WHERE id = ? AND user = ?",
            (conversation_id, user),
        ).fetchone()
        return row is not None


def delete_conversation(conversation_id: int, user: str = "") -> bool:
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM conversations WHERE id = ? AND user = ?",
            (conversation_id, user),
        )
        return cur.rowcount > 0
