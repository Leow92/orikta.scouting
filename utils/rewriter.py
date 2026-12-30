# utils/rewriter.py
#
# Follow-up query rewriter.  The router is stateless — it sees one query at
# a time — so a follow-up like "analyze the first one" would route blind.
# This module rewrites follow-ups into STANDALONE questions by resolving
# conversational references ("the first one", "him", "le deuxième") into
# the explicit player names, using the recent chat history as context.
#
# Runs on a small fast model (ministral-8b by default — 3b paraphrased and
# invented intent in French).  Any failure — API error, empty output,
# garbage — degrades to the original query, so the rewriter can never
# break a scouting question.

from __future__ import annotations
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
_FRENCH_MARKERS = re.compile(
    r"[àâçéèêëîïôùûüœ]"
    r"|\b(qui|le|la|les|des|une?|et|du|au|aux|avec|pour|dans|est|meilleurs?"
    r"|buteurs?|passeurs?|joueur|joueurs)\b",
    re.IGNORECASE,
)


def _guess_language(text: str) -> str:
    """Cheap heuristic — the rewriter must not translate the question, so
    the language constraint injected by llm_chat has to match the query."""
    return "Français" if _FRENCH_MARKERS.search(text or "") else "English"


def _conversation_block(history: list[dict]) -> str:
    lines = []
    for m in history[-_HISTORY_TURNS:]:
        role = "User" if m.get("role") == "user" else "Assistant"
        content = _CITE_MARKER.sub("", (m.get("content") or "").strip())
        if role == "Assistant" and len(content) > _ASSISTANT_CAP:
            content = content[:_ASSISTANT_CAP].rsplit(" ", 1)[0] + "…"
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def rewrite_followup(query: str, history: list[dict] | None) -> str:
    """Rewrite a follow-up question as a standalone question.  Returns the
    original query unchanged when there is no history or anything fails."""
    if not history:
        return query
    try:
        prompt = render(
            "rewriter_v0.2.j2",
            conversation=_conversation_block(history),
            query=query,
        )
        pipeline_log.log(f"[rewriter] Resolving follow-up ({REWRITER_MODEL})…")
        rewritten = llm_chat(
            prompt,
            language=_guess_language(query),
            model=REWRITER_MODEL,
            temperature=0,
            kind="rewriter",
        ).strip().strip('"').strip()
        if not rewritten or rewritten.startswith("⚠️"):
            pipeline_log.log("[rewriter] Failed — using original query", level="warning")
            return query
        return rewritten
    except Exception as e:
        pipeline_log.log(f"[rewriter] Crashed — using original query: {e}", level="warning")
        return query
