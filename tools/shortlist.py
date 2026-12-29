# tools/shortlist.py
#
# Stateful shortlists: save players for later, recall them in follow-up
# queries.  SQLite-backed — persists across sessions.
#
# Lists are USER-SCOPED: rows carry the session user (read from the
# request context — the chat worker tags every request), so a guest's
# shortlist never mixes with the owner's.  Outside a request (tests,
# scripts) everything lands in the "unknown" bucket, preserving the
# pre-isolation shared behavior.
#
# The orchestrator reaches this via the "shortlist" action; saved names are
# covered by the name-provenance guard like any other tool argument.

from __future__ import annotations
import os
import sqlite3
import time
from pathlib import Path
from typing import Optional

from tools.analyze import _t
import utils.pipeline_log as pipeline_log
import utils.telemetry as telemetry

VALID_OPERATIONS = ("add", "view", "clear")


def _db_path() -> Path:
    override = os.getenv("ORIKTA_SHORTLIST_DB")
    if override:
        return Path(override)
    return Path(__file__).parent.parent / ".data" / "shortlists.db"


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS shortlists ("
        " user TEXT NOT NULL DEFAULT '',"
        " list_name TEXT NOT NULL,"
        " player_name TEXT NOT NULL,"
        " created_at REAL NOT NULL,"
        " PRIMARY KEY (user, list_name, player_name))"
    )
    # Migration: pre-user-scoping table had PK (list_name, player_name).
    # SQLite cannot ALTER a PK — rebuild once, carrying rows with user=''.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(shortlists)")}
    if "user" not in cols:
        conn.executescript(
            """
            ALTER TABLE shortlists RENAME TO shortlists_old;
            CREATE TABLE shortlists (
                user TEXT NOT NULL DEFAULT '',
                list_name TEXT NOT NULL,
                player_name TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (user, list_name, player_name)
            );
            INSERT INTO shortlists (user, list_name, player_name, created_at)
                SELECT '', list_name, player_name, created_at FROM shortlists_old;
            DROP TABLE shortlists_old;
            """
        )
    return conn


def assign_orphans(user: str) -> int:
    """Claim pre-isolation rows (user='') for `user`. Idempotent."""
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE shortlists SET user = ? WHERE user = ''", (user,))
        return cur.rowcount


# ------------------------------------------------------------------ #
# Storage helpers (also used by the app sidebar)                      #
# ------------------------------------------------------------------ #
def get_shortlist(list_name: str = "default", user: str | None = None) -> list[str]:
    """Return the players saved on a list, in save order."""
    u = user if user is not None else telemetry.current_user()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT player_name FROM shortlists"
            " WHERE list_name = ? AND user = ? ORDER BY created_at",
            (list_name, u),
        ).fetchall()
    return [r[0] for r in rows]


def get_all_shortlists(user: str | None = None) -> dict[str, list[str]]:
    """Return {list_name: [players]} for every saved list of one user."""
    u = user if user is not None else telemetry.current_user()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT list_name, player_name FROM shortlists"
            " WHERE user = ? ORDER BY list_name, created_at",
            (u,),
        ).fetchall()
    out: dict[str, list[str]] = {}
    for list_name, player in rows:
        out.setdefault(list_name, []).append(player)
    return out


# ------------------------------------------------------------------ #
# Tool entry point (called by the orchestrator)                        #
# ------------------------------------------------------------------ #
def shortlist(
    operation: str,
    players: Optional[list] = None,
    list_name: str = "default",
    language: str = "English",
    user: str | None = None,
) -> str:
    """Shortlist tool: add / view / clear saved players. Returns markdown.
    `user` defaults to the current request's session user."""
    u = user if user is not None else telemetry.current_user()
    operation = (operation or "").strip().lower()
    players = [str(p).strip() for p in (players or []) if str(p).strip()]
    list_name = (list_name or "default").strip() or "default"

    if operation not in VALID_OPERATIONS:
        return _t(
            f"⚠️ Unknown shortlist operation '{operation}'. Valid: {', '.join(VALID_OPERATIONS)}.",
            f"⚠️ Opération de shortlist inconnue « {operation} ». Valides : {', '.join(VALID_OPERATIONS)}.",
            language,
        )

    # ---- add ----
    if operation == "add":
        if not players:
            return _t(
                "⚠️ shortlist add requires player names in args.players.",
                "⚠️ L'ajout au shortlist exige des noms de joueurs dans args.players.",
                language,
            )
        with _connect() as conn:
            now = time.time()
            for i, p in enumerate(players):
                conn.execute(
                    "INSERT OR IGNORE INTO shortlists"
                    " (user, list_name, player_name, created_at) VALUES (?, ?, ?, ?)",
                    (u, list_name, p, now + i),
                )
        saved = get_shortlist(list_name, user=u)
        pipeline_log.log(f"[shortlist] Added {players} to '{list_name}' ({len(saved)} total)", level="success")
        return _t(
            f"✅ Saved to **{list_name}**: {', '.join(players)}.\n\n"
            f"**{list_name}** now holds {len(saved)} player(s): {', '.join(saved)}.",
            f"✅ Enregistrés dans **{list_name}** : {', '.join(players)}.\n\n"
            f"**{list_name}** contient désormais {len(saved)} joueur(s) : {', '.join(saved)}.",
            language,
        )

    # ---- view ----
    if operation == "view":
        saved = get_shortlist(list_name, user=u)
        if not saved:
            pipeline_log.log(f"[shortlist] '{list_name}' is empty", level="warning")
            return _t(
                f"📌 Shortlist **{list_name}** is empty.",
                f"📌 Le shortlist **{list_name}** est vide.",
                language,
            )
        pipeline_log.log(f"[shortlist] Viewed '{list_name}' ({len(saved)} players)")
        return _t(
            f"📌 Shortlist **{list_name}** ({len(saved)} player(s)): " + ", ".join(f"**{p}**" for p in saved),
            f"📌 Shortlist **{list_name}** ({len(saved)} joueur(s)) : " + ", ".join(f"**{p}**" for p in saved),
            language,
        )

    # ---- clear ----
    with _connect() as conn:
        conn.execute(
            "DELETE FROM shortlists WHERE list_name = ? AND user = ?",
            (list_name, u),
        )
    pipeline_log.log(f"[shortlist] Cleared '{list_name}'", level="success")
    return _t(
        f"🗑️ Shortlist **{list_name}** cleared.",
        f"🗑️ Shortlist **{list_name}** vidé.",
        language,
    )
