# tests/test_citations.py
#
# Unit tests for ui/citations.py — the answer citation layer: [n] markers
# become clickable chips; sources are extracted from the tool outputs.

from __future__ import annotations
from types import SimpleNamespace

from ui.citations import (
    split_answer, has_citations, answer_pills,
    tool_names_from_logs, extract_sources, SEPARATOR,
)


def _log(message: str) -> SimpleNamespace:
    return SimpleNamespace(message=message, level="info", elapsed=0.1)


# ---------------------------------------------------------------------------
# Answer / body split
# ---------------------------------------------------------------------------
class TestSplitAnswer:

    def test_split_on_separator(self):
        content = "ANSWER" + SEPARATOR + "REPORT"
        answer, body = split_answer(content)
        assert answer == "ANSWER"
        assert body == "REPORT"

    def test_no_separator_returns_all(self):
        assert split_answer("REPORT") == ("REPORT", "")

    def test_multi_output_body_keeps_separators(self):
        content = "A" + SEPARATOR + "OUT1" + SEPARATOR + "OUT2"
        _, body = split_answer(content)
        assert body == "OUT1" + SEPARATOR + "OUT2"


# ---------------------------------------------------------------------------
# Marker detection and chip rendering
# ---------------------------------------------------------------------------
class TestChips:

    def test_has_citations(self):
        assert has_citations("Godo is closest [1].")
        assert not has_citations("Godo is closest.")
        assert not has_citations("array index [0] style [10] is fine") is False

    def test_markers_become_pills_with_tooltips(self):
        sources = [{"n": 1, "tool": "similar", "excerpt": "### Similar Players table"}]
        html = answer_pills("Godo is closest [1].", sources)
        assert '>similar<span class="orikta-tip">' in html
        assert 'orikta-tip' in html
        assert 'Source 1 · similar' in html
        assert 'Similar Players table' in html
        assert "[1]" not in html

    def test_tooltip_strips_html_and_escapes(self):
        sources = [{"n": 1, "tool": "analyze",
                    "excerpt": '<div style="x">card</div> ### Report <table>data</table>'}]
        html = answer_pills("see [1].", sources)
        tip = html.split('orikta-tip')[1]
        assert '<div' not in tip and '<table' not in tip   # tags stripped
        assert 'card' in tip and 'Report' in tip

    def test_tooltip_capped(self):
        sources = [{"n": 1, "tool": "t", "excerpt": "x" * 1000}]
        html = answer_pills("see [1].", sources)
        assert "…" in html and len(html.split("x" * 100)[0]) < 100000

    def test_pill_falls_back_to_number_without_sources(self):
        html = answer_pills("Godo is closest [1].")
        assert '>1</span>' in html

    def test_text_without_markers_unchanged(self):
        assert answer_pills("plain answer") == "plain answer"


# ---------------------------------------------------------------------------
# Sources extraction
# ---------------------------------------------------------------------------
class TestSources:

    def test_tool_names_from_logs_in_order(self):
        logs = [
            _log("[router] Tool: discover → {'position': 'striker'}"),
            _log("[discover] Pool size: 500 players"),
            _log("[router] Tool: analyze → ['R. Duval']"),
        ]
        assert tool_names_from_logs(logs) == ["discover", "analyze"]

    def test_sources_numbered_with_tool_names(self):
        body = "OUT1" + SEPARATOR + "OUT2"
        logs = [_log("[router] Tool: similar → ['D. Doué']")]
        sources = extract_sources(body, logs)
        assert [s["n"] for s in sources] == [1, 2]
        assert sources[0]["tool"] == "similar"
        assert sources[1]["tool"] == "tool"   # no log for the second output

    def test_excerpt_capped(self):
        sources = extract_sources("x" * 1000)
        assert len(sources[0]["excerpt"]) <= 601
        assert sources[0]["excerpt"].endswith("…")

    def test_truncated_note_not_a_source(self):
        body = "OUT1" + SEPARATOR + "_(Step budget reached — showing the results collected so far.)_"
        sources = extract_sources(body)
        assert len(sources) == 1

    def test_empty_body_no_sources(self):
        assert extract_sources("") == []
