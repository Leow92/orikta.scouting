# ui/citations.py
#
# Unified citation layer: every LLM narrative (the answer layer AND the tool
# reports) cites facts inline as `Metric — XXp`.  This module turns those
# citations into pills linked to the report's tables:
#   · metric_rows_from_tables() parses the deliverable's markdown tables
#   · metric_pills() wraps `Metric — XXp` citations (French aliases included)
#     in spans carrying data-metric — the client opens the exact table row
#     in the citation panel on click.
# Citations are verified against deterministic data: a pill only renders for
# a metric that exists in a table, so hallucinated names stay plain text
# and hallucinated values are exposed by the row shown in the panel.

from __future__ import annotations
import html
import re

SEPARATOR = "\n\n---\n\n"


def split_answer(content: str) -> tuple[str, str]:
    """Split a deliverable into (answer, body) on the first separator.
    No separator → (content, "") — a plain tool output with no answer layer."""
    if SEPARATOR in content:
        answer, _, body = content.partition(SEPARATOR)
        return answer, body
    return content, ""


def _norm_metric(s: str) -> str:
    return " ".join((s or "").lower().split())


# French renderings of the standard metric names — narratives written in
# French sometimes translate metric names despite the English-identifier
# rule; these aliases keep the citations linkable to the table rows.
_METRIC_ALIASES = {
    "buts par 90": "goals per 90",
    "passes décisives par 90": "assists per 90",
    "passes decisives par 90": "assists per 90",
    "g+a par 90": "g+a per 90",
    "buts+passes décisives par 90": "g+a per 90",
    "contribution offensive par 90": "g+a per 90",
    "tirs par 90": "shots per 90",
    "précision de tir": "shot accuracy %",
    "précision du tir": "shot accuracy %",
    "précision des tirs": "shot accuracy %",
    "passes clés par 90": "key passes per 90",
    "passes cle par 90": "key passes per 90",
    "passes complétées": "pass completion %",
    "précision des passes": "pass completion %",
    "complétion de passe": "pass completion %",
    "completion de passe": "pass completion %",
    "tacles par 90": "tackles per 90",
    "interceptions par 90": "interceptions per 90",
    "blocs par 90": "blocks per 90",
    "contres par 90": "blocks per 90",
    "dribbles par 90": "dribbles per 90",
    "réussite au dribble": "dribble success %",
    "réussite de dribble": "dribble success %",
    "succès au dribble": "dribble success %",
    "taux de réussite de dribble": "dribble success %",
    "duels gagnés": "duels won %",
    "duels gagnés %": "duels won %",
    "fautes par 90": "fouls per 90",
    "fautes subies par 90": "fouls drawn per 90",
    "arrêts par 90": "saves per 90",
    "buts encaissés par 90": "goals conceded per 90",
}


# Inline metric references inside table cells, e.g. discover's
# "Métriques clés" column: "Blocks per 90 (95p) · Dribble Success % (90p)"
_INLINE_METRIC_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9 %+/&'.-]*?)\s*\((\d{1,3}(?:\.\d+)?)p\)"
)


def metric_rows_from_tables(md_text: str) -> dict[str, dict]:
    """Parse the deliverable's markdown tables into
    {normalized metric: {"name": original, "data": "Col: val · Col: val"}}
    — the data behind every `Metric — XXp` citation.  Two table shapes:
    metric-name first column (analyze, compare) and inline
    "Name (XXp)" references inside cells (discover)."""
    rows: dict[str, dict] = {}
    lines = (md_text or "").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        is_table = line.startswith("|") and i + 1 < len(lines) \
            and set(lines[i + 1].strip()) <= set("|-: ")
        if not is_table:
            i += 1
            continue
        header = [c.strip() for c in line.strip("|").split("|")]
        i += 2
        while i < len(lines) and lines[i].strip().startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if cells and cells[0]:
                pairs = " · ".join(
                    f"{h}: {c}" for h, c in zip(header[1:], cells[1:])
                    if c and c != "—"
                )
                key = _norm_metric(cells[0])
                if pairs and key not in rows:
                    rows[key] = {"name": cells[0], "data": pairs}
            # inline "Name (XXp)" references in any cell (discover shape)
            for cell in cells:
                for m in _INLINE_METRIC_RE.finditer(cell):
                    name, val = m.group(1).strip(), m.group(2)
                    key = _norm_metric(name)
                    if key not in rows:
                        rows[key] = {"name": name, "data": f"Percentile: {val}p"}
            i += 1
    return rows


def metric_pills(text: str, rows: dict[str, dict] | None = None) -> str:
    """Wrap `Metric — XXp` citations for metrics present in the report's
    tables in clickable pills (data-metric → the table's exact row name).
    French aliases of the standard metric names are recognised too;
    unknown metrics and plain prose are left untouched."""
    by_metric = rows or {}
    if not by_metric or not text:
        return text

    # resolve aliases → table keys, and build the match alternation over
    # both (longest first so a longer name wins over a shorter prefix)
    alias_to_key = {
        alias: key for alias, key in _METRIC_ALIASES.items() if key in by_metric
    }
    match_names: dict[str, str] = {k: k for k in by_metric}
    match_names.update(alias_to_key)
    alternation = sorted((re.escape(n) for n in match_names), key=len, reverse=True)
    cite_re = re.compile(
        r"\b(" + "|".join(alternation) + r")\s*—\s*(\d{1,3}(?:\.\d+)?)p\b",
        re.IGNORECASE,
    )

    def _wrap(m: re.Match) -> str:
        written, val = m.group(1).strip(), m.group(2)
        norm = _norm_metric(written)
        key = alias_to_key.get(norm, norm)
        entry = by_metric.get(key)
        label = html.escape(f"{written} — {val}p")
        if not entry:
            return label
        attr = html.escape(entry["name"], quote=True)   # table's exact name
        return (f'<span class="orikta-metric" data-metric="{attr}" '
                f'data-value="{val}">{label}</span>')

    return cite_re.sub(_wrap, text)
