# utils/rewriter.py
#
# Follow-up query rewriter.  The router is stateless — it sees one query at
# a time — so a follow-up like "analyze the first one" would route blind.
# This module rewrites follow-ups into STANDALONE questions by resolving
# conversational references ("the first one", "him", "le deuxième") into
# the explicit player names, using the recent chat history as context.
#
# Runs on a small fast model (ministral-8b by default — 3b paraphrased and
# invented intent in French).  Output contract (rewriter_v0.4): a JSON
# object {"has_references": bool, "standalone_question": str}, so a
# contract violation is observable instead of silent.  Any failure — API
# error, empty output, unusable output — degrades to the original query,
# so the rewriter can never break a scouting question.

from __future__ import annotations
import json
import os
import re

from prompts.render import render
from utils.llm_client import llm_chat
import utils.pipeline_log as pipeline_log

REWRITER_MODEL = os.getenv("MISTRAL_REWRITER_MODEL", "ministral-8b-latest")

_HISTORY_TURNS = 4        # last N messages used as context
_ASSISTANT_CAP = 400      # chars of assistant text per turn (answer layer's
                          # verdict sits on top, so leading names survive)

_CITE_MARKER = re.compile(r"\s*\[\d+\]")
# Ranking-table row: | 1 | **J. Jacquet** | Liverpool | …  — first cell is
# the rank, second the player name.  Only our own tool tables match this.
_RANK_ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|")
_FRENCH_MARKERS = re.compile(
    r"[àâçéèêëîïôùûüœ]"
    r"|\b(qui|le|la|les|des|une?|et|du|au|aux|avec|pour|dans|est|meilleurs?"
    r"|buteurs?|passeurs?|joueur|joueurs"
    # acceptance words — "oui!" carries no other language signal
    r"|oui|d'accord|daccord|vas-y|vasy|pourquoi pas|ça marche|ca marche"
    # offer-answer fragments — "sur Schick stp" must not read as English
    r"|sur|stp|svp|alors|merci|donc|chez|aussi)\b",
    re.IGNORECASE,
)


def _guess_language(text: str) -> str:
    """Cheap heuristic — the rewriter must not translate the question, so
    the language constraint injected by llm_chat has to match the query."""
    return "Français" if _FRENCH_MARKERS.search(text or "") else "English"


def _ranked_players(history: list[dict]) -> list[str]:
    """Player names of the most recent ranking table in the history, in
    rank order — extracted deterministically.  A small rewriter model
    parsing a wide markdown table drops middle rows; handed a flat list,
    it only has to copy."""
    for m in reversed(history[-_HISTORY_TURNS:]):
        if m.get("role") != "assistant":
            continue
        names: list[str] = []
        for line in (m.get("content") or "").splitlines():
            hit = _RANK_ROW.match(line.strip())
            if not hit:
                continue
            name = hit.group(2).strip().strip("*").strip()
            if name and not name[0].isdigit() and name not in names:
                names.append(name)
        if names:
            return names
    return []


def _conversation_block(history: list[dict]) -> str:
    lines = []
    for m in history[-_HISTORY_TURNS:]:
        role = "User" if m.get("role") == "user" else "Assistant"
        content = _CITE_MARKER.sub("", (m.get("content") or "").strip())
        if role == "Assistant" and len(content) > _ASSISTANT_CAP:
            # keep head AND tail — follow-up offers live at the end of the
            # answer ("Souhaitez-vous une analyse plus poussée…?")
            half = _ASSISTANT_CAP // 2
            head = content[:half].rsplit(" ", 1)[0]
            tail = content[-half:].lstrip()
            content = f"{head} … {tail}"
        lines.append(f"{role}: {content}")
    block = "\n\n".join(lines)
    players = _ranked_players(history)
    if players:
        block += ("\n\nPlayers listed in the most recent ranking, in rank "
                  "order: " + ", ".join(players))
    return block


REWRITE_PROMPT = "rewriter.j2"   # shared with evals/run_rewrite_eval.py


def _parse_rewrite_output(raw: str) -> tuple[str | None, bool]:
    """Parse the rewriter model's output.  Returns (question, structured).

    structured=True  — the model respected the JSON contract
                       ({"has_references": …, "standalone_question": …}).
    structured=False — contract violation; the raw text is used as the
                       question when usable (v0.3 behavior), so a plain-text
                       answer never loses the rewrite.
    (None, False)    — nothing usable; caller degrades to the original query.
    """
    text = (raw or "").strip()
    if not text:
        return None, False
    if text.startswith("```"):                       # markdown fence
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    if text.startswith("{"):
        try:
            question = json.loads(text).get("standalone_question")
        except (json.JSONDecodeError, AttributeError):
            return None, False                       # brace garbage
        if isinstance(question, str) and question.strip():
            return question.strip().strip('"').strip(), True
        return None, False
    return text.strip().strip('"').strip(), False    # plain-text fallback


def rewrite_followup(query: str, history: list[dict] | None) -> str:
    """Rewrite a follow-up question as a standalone question.  Returns the
    original query unchanged when there is no history or anything fails."""
    if not history:
        return query
    try:
        prompt = render(
            REWRITE_PROMPT,
            conversation=_conversation_block(history),
            query=query,
        )
        pipeline_log.log(f"[rewriter] Resolving follow-up ({REWRITER_MODEL})…")
        raw = llm_chat(
            prompt,
            language=_guess_language(query),
            model=REWRITER_MODEL,
            temperature=0,
            kind="rewriter",
            json_mode=True,
        )
        if not raw or raw.startswith("⚠️"):
            pipeline_log.log("[rewriter] Failed — using original query", level="warning")
            return query
        question, structured = _parse_rewrite_output(raw)
        if question is None:
            pipeline_log.log("[rewriter] Unusable output — using original query",
                             level="warning")
            return query
        if not structured:
            # Observable degradation: the model ignored the JSON contract.
            pipeline_log.log("[rewriter] JSON contract violated — used raw output",
                             level="warning")
        return question
    except Exception as e:
        pipeline_log.log(f"[rewriter] Crashed — using original query: {e}", level="warning")
        return query
