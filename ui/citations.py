# ui/citations.py
#
# Citation layer for the answer: the answer LLM emits [n] markers referencing
# the numbered tool outputs (sources).  The UI turns them into clickable chips
# that open a right drawer showing the tool name and a source excerpt.

from __future__ import annotations
import re

SEPARATOR = "\n\n---\n\n"
_CITE_RE = re.compile(r"\[(\d{1,2})\]")
_TOOL_RE = re.compile(r"\[router\] Tool: (\w+)")
_TRUNCATED_NOTE_PREFIXES = ("_(Step budget", "_(Budget")


def split_answer(content: str) -> tuple[str, str]:
    """Split a deliverable into (answer, body) on the first separator.
    No separator → (content, "") — a plain tool output with no answer layer."""
    if SEPARATOR in content:
        answer, _, body = content.partition(SEPARATOR)
        return answer, body
    return content, ""


def has_citations(answer: str) -> bool:
    return bool(_CITE_RE.search(answer))


_TAG_RE = re.compile(r"<[^>]+>")


def _tooltip_text(excerpt: str, cap: int = 350) -> str:
    """Flatten a source excerpt for a hover tooltip: strip HTML tags,
    escape the rest, cap the length."""
    import html as _html
    text = _TAG_RE.sub(" ", excerpt or "")
    text = " ".join(text.split())
    if len(text) > cap:
        text = text[:cap] + "…"
    return _html.escape(text)


def answer_pills(answer: str, sources: list[dict] | None = None) -> str:
    """Replace [n] markers with pills labelled by the TOOL NAME, each
    carrying a pure-CSS hover tooltip with the source excerpt."""
    by_n = {s["n"]: s for s in (sources or [])}

    def _pill(m: re.Match) -> str:
        n = int(m.group(1))
        src = by_n.get(n)
        label = (src or {}).get("tool") or m.group(1)
        if src:
            tip = (f'<span class="orikta-tip"><b>Source {n} · {label}</b>'
                   f'<br>{_tooltip_text(src.get("excerpt", ""))}</span>')
            return f'<span class="orikta-cite">{label}{tip}</span>'
        return f'<span class="orikta-cite">{label}</span>'
    return _CITE_RE.sub(_pill, answer)


def tool_names_from_logs(logs) -> list[str]:
    """Tool names in execution order, from the router's pipeline logs."""
    names: list[str] = []
    for e in logs or []:
        m = _TOOL_RE.search(getattr(e, "message", "") or "")
        if m:
            names.append(m.group(1))
    return names


def extract_sources(body: str, logs=None) -> list[dict]:
    """Sources = the tool outputs beneath the answer, in order.
    Returns [{n, tool, excerpt}] with excerpts capped for the drawer."""
    parts = [
        p for p in body.split(SEPARATOR)
        if p.strip() and not p.strip().startswith(_TRUNCATED_NOTE_PREFIXES)
    ]
    tools = tool_names_from_logs(logs)
    sources: list[dict] = []
    for i, part in enumerate(parts, 1):
        excerpt = part.strip()
        if len(excerpt) > 600:
            excerpt = excerpt[:600] + "…"
        sources.append({
            "n": i,
            "tool": tools[i - 1] if i <= len(tools) else "tool",
            "excerpt": excerpt,
        })
    return sources
