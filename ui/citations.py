# ui/citations.py
#
# Unified citation layer: every LLM narrative (the answer layer AND the tool
# reports) cites facts inline as `[[Metric Name]]` tokens.  This module
# turns those citations into pills linked to the report's tables:
#   · metric_rows_from_tables() parses the deliverable's markdown tables
#   · apply_citations() renders `[[Metric Name]]` tokens as pills whose
#     name AND percentile come from the table row — the LLM never writes
#     a value, so citations cannot drift from the data.  Content predating
#     tokens (stored history) falls back to the legacy `Metric — XXp`
#     prose regex (metric_pills).
# The client opens the exact table row in the citation panel on click.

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
# The reverse direction covers French tables ("Valeur marchande") cited
# with the English identifier the prompt asks the model to use.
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
    "valeur marchande": "market value",
    "valeur de marché": "market value",
    "valeur du joueur": "market value",
    "market value": "valeur marchande",
}


# Inline metric references inside table cells, e.g. discover's
# "Métriques clés" column: "Blocks per 90 (95p) · Dribble Success % (90p)"
_INLINE_METRIC_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9 %+/&'.-]*?)\s*\((\d{1,3}(?:\.\d+)?)p\)"
)

# `[[Metric Name]]` citation tokens — the current citation grammar.  The
# LLM only names the metric; the rendered pill (name + percentile) is
# built from the deterministic table row, so names and values cannot
# drift from the data.
_TOKEN_RE = re.compile(r"\[\[([^\[\]\n]{2,80}?)\]\]")

# Models sometimes wrap the VALUE in a token too ("[[96.5p]]") despite the
# prompt — such tokens are recognised and folded into the adjacent pill
# or rendered as plain text; raw brackets never reach the user.
_VALUE_TOKEN_RE = re.compile(r"\d{1,3}(?:[.,]\d+)?\s*p", re.IGNORECASE)

# words allowed between a name pill and a stray value for the value to be
# considered a duplicate of the pill's ("is", "at", "both at", "sits at", …)
_GLUE_WORDS = {"is", "at", "of", "est", "à", "de", "et", "and",
               "sits", "ranks", "sits at", "ranks at",
               "both", "both at", "both sit at"}

# first number in a table cell ("96.5", "96,5", "96")
_CELL_NUM_RE = re.compile(r"\d{1,3}(?:[.,]\d+)?")


def _row_percentiles(header: list[str], cells: list[str]) -> list[str]:
    """Percentile values carried by a table row: `Percentile` columns and
    `(p)` columns (compare shape).  Normalized to dot decimals."""
    vals: list[str] = []
    for h, c in zip(header[1:], cells[1:]):
        hl = (h or "").lower()
        if ("percentile" in hl or hl.endswith("(p)")) and c:
            m = _CELL_NUM_RE.search(c)
            if m:
                v = m.group(0).replace(",", ".")
                if v not in vals:
                    vals.append(v)
    return vals


def _row_values(header: list[str], cells: list[str]) -> list[str]:
    """Non-percentile display values carried by a table row — e.g. a
    market value "€12.5M (Transfermarkt, …)" in a Field/Value table.
    Trimmed at the first parenthesis so pills stay compact; the full
    text stays in the table row the pill opens."""
    vals: list[str] = []
    for h, c in zip(header[1:], cells[1:]):
        hl = (h or "").lower()
        if "percentile" in hl or hl.endswith("(p)"):
            continue
        c = c.strip()
        if not c or c == "—":
            continue
        v = c.split(" (")[0].strip()
        if v and v not in vals:
            vals.append(v)
    return vals


def metric_rows_from_tables(md_text: str) -> dict[str, dict]:
    """Parse the deliverable's markdown tables into
    {normalized metric: {"name": original, "data": "Col: val · Col: val",
                          "percentiles": [..]}}
    — the data behind every citation.  Two table shapes:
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
        header = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
        i += 2
        while i < len(lines) and lines[i].strip().startswith("|"):
            cells = [c.strip().replace("**", "")
                     for c in lines[i].strip().strip("|").split("|")]
            if cells and cells[0]:
                pairs = " · ".join(
                    f"{h}: {c}" for h, c in zip(header[1:], cells[1:])
                    if c and c != "—"
                )
                key = _norm_metric(cells[0])
                if pairs and key not in rows:
                    pcts = _row_percentiles(header, cells)
                    rows[key] = {"name": cells[0], "data": pairs,
                                 "percentiles": pcts,
                                 "values": [] if pcts
                                 else _row_values(header, cells)}
            # inline "Name (XXp)" references in any cell (discover shape)
            for cell in cells:
                for m in _INLINE_METRIC_RE.finditer(cell):
                    name, val = m.group(1).strip(), m.group(2)
                    key = _norm_metric(name)
                    if key not in rows:
                        rows[key] = {"name": name, "data": f"Percentile: {val}p",
                                     "percentiles": [val]}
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
    # decimal separator: `.` or `,` — French narratives localize "96.5p"
    # into "96,5p"; both must pill, `data-value` is normalized to dots
    cite_re = re.compile(
        r"\b(" + "|".join(alternation) + r")\s*—\s*(\d{1,3}(?:[.,]\d+)?)p\b",
        re.IGNORECASE,
    )

    def _wrap(m: re.Match) -> str:
        written, raw = m.group(1).strip(), m.group(2)
        val = raw.replace(",", ".")
        norm = _norm_metric(written)
        key = alias_to_key.get(norm, norm)
        entry = by_metric.get(key)
        label = html.escape(f"{written} — {raw}p")
        if not entry:
            return label
        attr = html.escape(entry["name"], quote=True)   # table's exact name
        return (f'<span class="orikta-metric" data-metric="{attr}" '
                f'data-value="{val}">{label}</span>')

    return cite_re.sub(_wrap, text)


def _is_glue(gap: str) -> bool:
    """True when the text between two tokens is only punctuation/spacing
    plus at most a short connector word ("is", "at", "sits at", …)."""
    core = re.sub(r"[\s,—–:;,.!?()·]+", " ", gap or "").strip().lower()
    return not core or core in _GLUE_WORDS


def _norm_value(v: str) -> str:
    """Normalize a percentile literal for comparison: "96,5 p" → "96.5"."""
    return (v or "").strip().lower().rstrip("p").strip().replace(",", ".")


_dup_re_cache: dict[str, "re.Pattern[str]"] = {}


def _dup_after_pill_re(pct: str) -> "re.Pattern[str]":
    """Matches a glue gap + the pill's own value, written out again in
    plain text right after the pill: "… — 96.5p is 96.5p" → strip the
    duplicate.  The trailing "p" is optional — models also write the bare
    number ("[[Duels Won %]] at 7.7 is abysmal") despite the prompt.
    Comparison words ("against", "vs") are NOT glue — a value after them
    is a real comparison and is kept."""
    val = _norm_value(pct)
    if val not in _dup_re_cache:
        # re.escape() escapes spaces as "\ " (special in VERBOSE mode) —
        # turn them into \s+ so multi-word glue ("both at") matches
        glue = "|".join(
            re.escape(w).replace(r"\ ", r"\s+")
            for w in sorted(_GLUE_WORDS, key=len, reverse=True)
        )
        # bare-value form must not eat the start of a following word
        # ("at 7.7 percent" keeps "percent"); the "p" form is unrestricted
        _dup_re_cache[val] = re.compile(
            r"[\s,—–:;,()]*(?:" + glue + r")?[\s,—–:;,()]*"
            + re.escape(val).replace(r"\.", r"[.,]")
            + r"(?:\s*p\b|(?!\w))(?:\s*[)\]])?",
            re.IGNORECASE,
        )
    return _dup_re_cache[val]


def render_citation_tokens(text: str, rows: dict[str, dict] | None = None) -> str:
    """Replace `[[Metric Name]]` citation tokens with pills built from the
    report's table rows.  The LLM only names the metric; the pill's label
    (exact name + exact percentile) comes from the deterministic table,
    so citation names and values cannot drift from the data.

    Robust to grammar misuse: a token naming an unknown metric degrades
    to plain text, and a value-only token ("[[96.5p]]" — models write
    these despite the prompt) is folded into an adjacent pill or shown
    as plain text.  Raw brackets never reach the user, even when no
    table rows were parsed."""
    by_metric = rows or {}
    if not text or "[[" not in text:
        return text

    alias_to_key = {
        alias: key for alias, key in _METRIC_ALIASES.items() if key in by_metric
    }

    def _numeric_values(entry: dict) -> list[str]:
        # only numeric-looking values render in a pill ("€800K") —
        # identity text ("Dijon FCO", "ST") stays in the table row
        return [v for v in (entry.get("values") or [])
                if any(ch.isdigit() for ch in v)]

    def _pill(entry: dict) -> str:
        pcts = entry.get("percentiles") or []
        label = entry["name"]
        if pcts:
            label += " — " + "/".join(f"{v}p" for v in pcts)
        else:
            vals = _numeric_values(entry)
            if vals:
                label += " — " + "/".join(vals)
        attr = html.escape(entry["name"], quote=True)   # table's exact name
        val = pcts[0] if pcts else ""
        return (f'<span class="orikta-metric" data-metric="{attr}" '
                f'data-value="{val}">{html.escape(label)}</span>')

    def _value_pill(entry: dict) -> str:
        """Value-only pill — used when the sentence already names the
        player just before the token ("Michael Olise's [[M. Olise]]");
        the full name would read as a stutter.  Still clickable: the
        data-metric attribute keeps the table row's exact name."""
        vals = _numeric_values(entry)
        label = "/".join(vals) if vals else entry["name"]
        attr = html.escape(entry["name"], quote=True)
        return (f'<span class="orikta-metric" data-metric="{attr}" '
                f'data-value="">{html.escape(label)}</span>')

    def _entry_for(written: str):
        norm = _norm_metric(written)
        key = alias_to_key.get(norm, norm)
        entry = by_metric.get(key)
        if entry:
            return entry
        # fallback: a UNIQUE row whose name contains the written name —
        # "Mbappé" resolves to the "Kylian Mbappé" row; ambiguous or
        # too-short tokens never resolve
        if len(norm) >= 4:
            hits = [k for k in by_metric if norm in k and k != norm]
            if len(hits) == 1:
                return by_metric[hits[0]]
        return None

    matches = list(_TOKEN_RE.finditer(text))
    if not matches:
        return text

    # classify each token: ("value", literal) or ("name", entry-or-None)
    kinds = []
    for m in matches:
        content = m.group(1).strip()
        if _VALUE_TOKEN_RE.fullmatch(content):
            kinds.append(("value", content))
        else:
            kinds.append(("name", _entry_for(content)))

    out: list[str] = []
    last = 0
    for i, (m, (kind, payload)) in enumerate(zip(matches, kinds)):
        if kind == "value":
            # a pill right before (… [[G+A per 90]] is [[98.3p]]) or right
            # after (… [[98.3p]] [[G+A per 90]] output) already carries
            # the authoritative value — drop the stray duplicate
            prev_pill = i > 0 and kinds[i - 1][0] == "name" \
                and kinds[i - 1][1] is not None
            next_pill = i + 1 < len(kinds) and kinds[i + 1][0] == "name" \
                and kinds[i + 1][1] is not None
            glued_prev = prev_pill and _is_glue(
                text[matches[i - 1].end():m.start()])
            # fold into the NEXT pill only when the value is that pill's
            # value — otherwise it belongs to a preceding plain name
            next_entry = kinds[i + 1][1] if next_pill else None
            next_val = (next_entry.get("percentiles") or [""])[0] \
                if next_entry else ""
            glued_next = next_pill and _is_glue(
                text[m.end():matches[i + 1].start()]) \
                and _norm_value(payload) == _norm_value(next_val)
            if glued_prev:
                last = m.end()          # drop glue gap + value together
                continue
            if glued_next:
                out.append(text[last:m.start()])   # keep text before value
                last = matches[i + 1].start()      # drop value + glue
                continue
            out.append(text[last:m.start()])
            out.append(html.escape(payload))       # standalone value → text
            last = m.end()
            continue
        out.append(text[last:m.start()])
        if payload:                                # known metric → pill
            pcts = payload.get("percentiles") or []
            # value pill right after the name is already written in the
            # sentence ("Michael Olise's [[M. Olise]]") → value only
            if not pcts:
                window = text[max(0, m.start() - 40):m.start()].lower()
                words = [w for w in _norm_metric(payload["name"]).split()
                         if len(w) >= 4]
                if any(w in window for w in words):
                    out.append(_value_pill(payload))
                    last = m.end()
                    vals = _numeric_values(payload)
                    if vals:
                        dm = _dup_after_pill_re(vals[0]).match(text, last)
                        if dm:
                            last = dm.end()
                    continue
            out.append(_pill(payload))
            last = m.end()
            # strip a plain-text duplicate of the pill's value right after
            # it ("[[G+A per 90]] is 98.3p" — the pill already shows it).
            # Value pills (market value etc.) dedup too, but only against
            # numeric-looking values — short text values ("ST") must stay.
            dedup_vals = pcts or [
                v for v in (payload.get("values") or [])
                if any(ch.isdigit() for ch in v)
            ]
            if dedup_vals:
                dm = _dup_after_pill_re(dedup_vals[0]).match(text, last)
                if dm:
                    last = dm.end()
        else:                                      # unknown → plain text
            out.append(html.escape(m.group(1).strip()))
            last = m.end()
    out.append(text[last:])
    return "".join(out)


def apply_citations(text: str, rows: dict[str, dict] | None = None) -> str:
    """Single entry point for citation rendering.  Current grammar:
    `[[Metric Name]]` tokens.  Content predating tokens (stored history)
    falls back to the legacy `Metric — XXp` prose regex."""
    if not text:
        return text
    if "[[" in text:
        return render_citation_tokens(text, rows)
    return metric_pills(text, rows)
