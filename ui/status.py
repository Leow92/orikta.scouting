# ui/status.py
#
# One-line live status derived from pipeline log entries.  Rendered on top
# of the full log block in the app while a report is generating.

from __future__ import annotations
import re

from utils.pipeline_log import LogEntry


def thinking_line(entries: list[LogEntry]) -> str:
    """Most recent recognizable pipeline step as a friendly one-liner.

    The orchestrator's thought is the star: while a tool runs, the status
    shows the tool's name followed by the sentence the orchestrator used
    to justify the call — the thought stays visible for the whole tool
    execution instead of being replaced by static fragments.  Falls back
    to per-tool fragments (no thought available) and then to generic
    "working" lines.
    """
    if not entries:
        return "**Orikta** — starting…"

    # Phase markers only — tool-internal progress lines (API-football
    # lookups, pool fetches) never override the phase.
    phase = None
    for e in reversed(entries):
        m = e.message
        if (_is_narrative(m) or "[router] final_answer" in m
                or "[router] Tool: " in m or "[router] Thought:" in m
                or "[router] Orchestrator turn" in m):
            phase = m
            break

    if phase is None:
        for e in reversed(entries):
            m = e.message
            if "Searching API-football" in m:
                return "**Data** — fetching player data…"
            if "Fetching league pool" in m or "Fetching pool" in m:
                return "**Data** — fetching the league pool…"
        return "**Orikta** — working…"

    if _is_narrative(phase):
        return "✍️ **Narrative** — writing the scouting report…"
    if "[router] final_answer" in phase:
        return "**Orchestrator** — assembling the answer…"
    if "[router] Tool: " in phase:
        tool = _tool_label(phase)
        thought = _latest_thought(entries)
        if thought:
            return f"**{tool}** — _{thought}_"
        return _tool_fallback(phase)
    if "[router] Thought:" in phase:
        thought = phase.split("Thought:", 1)[1].strip()
        return f"**Orchestrator** — _{thought}_"
    return "**Orchestrator** — planning…"


_TOOL_LABELS = {
    "analyze": "Analyze", "compare": "Compare", "grade": "Grade",
    "similar": "Similar", "discover": "Discover", "shortlist": "Shortlist",
    "trend": "Trend", "market_value": "Market value",
}


def _tool_label(log_line: str) -> str:
    name = log_line.split("Tool:", 1)[1].split("→", 1)[0].strip()
    return _TOOL_LABELS.get(name, name.replace("_", " ").title())


def _latest_thought(entries: list[LogEntry]) -> str | None:
    for e in reversed(entries):
        if "[router] Thought:" in e.message:
            return e.message.split("Thought:", 1)[1].strip()
    return None


def _is_narrative(m: str) -> bool:
    return ("Calling LLM for scouting narrative" in m
            or "Calling LLM for comparison narrative" in m
            or "[narrative] Calling LLM narrative" in m
            or "[narrative] Streaming LLM narrative" in m
            or "[router] Synthesizing answer" in m)


def _tool_fallback(m: str) -> str:
    """Per-tool fragments — only when the orchestrator gave no thought."""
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
    if "[router] Tool: shortlist" in m:
        op = m.split("→", 1)[-1].strip().split(" (")[0]
        if op == "add":
            return "**Shortlist** — saving the players…"
        if op == "clear":
            return "**Shortlist** — clearing the list…"
        return "**Shortlist** — recalling your saved players…"
    if "[router] Tool: trend" in m:
        names = re.findall(r"'([^']+)'", m.split("→", 1)[-1])
        who = names[0] if names else "player"
        return f"**Trend** — analyzing {who}'s season-over-season evolution…"
    return "**Orikta** — working…"
