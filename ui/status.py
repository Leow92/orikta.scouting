# ui/status.py
#
# One-line live status derived from pipeline log entries.  Rendered on top
# of the full log block in the app while a report is generating.

from __future__ import annotations
import re

from utils.pipeline_log import LogEntry


def thinking_line(entries: list[LogEntry]) -> str:
    """Most recent recognizable pipeline step as a friendly one-liner.

    Scans backwards so the latest step wins.  Falls back to a generic
    "working" line when no marker matches.
    """
    if not entries:
        return "**Orikta** — starting…"
    for e in reversed(entries):
        m = e.message
        if "[router] Thought:" in m:
            thought = m.split("Thought:", 1)[1].strip()
            return f"**Orchestrator** — _{thought}_"
        if "[router] Tool: analyze" in m:
            names = re.findall(r"'([^']+)'", m.split("→", 1)[-1])
            who = names[0] if names else "player"
            return f"**Analyze** — building the scouting report for {who}…"
        if "[router] Tool: grade" in m:
            names = re.findall(r"'([^']+)'", m.split("→", 1)[-1])
            who = names[0] if names else "player"
            return f"**Grade** — computing the /100 grade for {who}…"
        if "[router] Tool: compare" in m:
            names = re.findall(r"'([^']+)'", m.split("→", 1)[-1])
            who = " vs ".join(names[:2]) if len(names) >= 2 else "the duel"
            return f"⚔️ **Compare** — {who}…"
        if "[router] Tool: similar" in m:
            names = re.findall(r"'([^']+)'", m.split("→", 1)[-1])
            who = names[0] if names else "player"
            return f"**Similar** — scanning the league pool for players like {who}…"
        if "[router] Tool: discover" in m:
            league = re.search(r"'league':\s*'([^']+)'", m)
            where = league.group(1) if league else "the league"
            return f"🌟 **Discover** — ranking the shortlist in {where}…"
        if ("Calling LLM for scouting narrative" in m
                or "Calling LLM for comparison narrative" in m
                or "[narrative] Calling LLM narrative" in m):
            return "✍️ **Narrative** — writing the scouting report…"
        if "[router] Orchestrator turn" in m:
            return "**Orchestrator** — planning…"
        if "[router] final_answer — sources" in m:
            return "**Orchestrator** — assembling the answer…"
        if "Searching API-football" in m:
            return "**Data** — fetching player data…"
        if "Fetching league pool" in m or "Fetching pool" in m:
            return "**Data** — fetching the league pool…"
    return "**Orikta** — working…"
