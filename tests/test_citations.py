# tests/test_citations.py
#
# Unit tests for ui/citations.py — the unified citation layer: `Metric — XXp`
# citations (in the answer layer AND the tool reports) become pills linked to
# the report's table rows.

from __future__ import annotations

from ui.citations import (
    split_answer, SEPARATOR, metric_rows_from_tables, metric_pills,
)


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
# Metric pills — the single citation grammar
# ---------------------------------------------------------------------------
class TestMetricPills:

    TABLE = (
        "| Metric | Per90 | Percentile |\n"
        "|---|---|---|\n"
        "| Duels Won % | 0.674 | 90.4 |\n"
        "| Key Passes per 90 | 0.145 | 13.7 |\n"
    )

    def test_rows_parsed_from_markdown_table(self):
        rows = metric_rows_from_tables(self.TABLE)
        assert "duels won %" in rows
        assert rows["duels won %"]["name"] == "Duels Won %"
        assert "0.674" in rows["duels won %"]["data"]
        assert "90.4" in rows["duels won %"]["data"]

    def test_citation_wrapped_with_row_link(self):
        rows = metric_rows_from_tables(self.TABLE)
        out = metric_pills("His Duels Won % — 90p is elite.", rows)
        assert 'class="orikta-metric"' in out
        assert 'data-metric="Duels Won %"' in out
        assert out.startswith("His ")            # prose before the name untouched

    def test_french_alias_links_to_english_row(self):
        table = (
            "| Metric | Per90 | Percentile |\n"
            "|---|---|---|\n"
            "| Shot Accuracy % | 0.250 | 24.3 |\n"
        )
        rows = metric_rows_from_tables(table)
        out = metric_pills("Sa précision de tir — 24p reste faible.", rows)
        assert 'class="orikta-metric"' in out
        assert 'data-metric="Shot Accuracy %"' in out   # table's exact name
        assert "précision de tir — 24p" in out           # label keeps French wording

    def test_unknown_metric_not_wrapped(self):
        rows = metric_rows_from_tables(self.TABLE)
        out = metric_pills("Some Metric — 42p here.", rows)
        assert "orikta-metric" not in out

    def test_no_tables_no_wrapping(self):
        out = metric_pills("Duels Won % — 90p is elite.")
        assert "orikta-metric" not in out

    def test_plain_text_without_citations_unchanged(self):
        rows = metric_rows_from_tables(self.TABLE)
        assert metric_pills("no citations here", rows) == "no citations here"

    def test_percent_in_prose_not_wrapped(self):
        rows = metric_rows_from_tables(self.TABLE)
        out = metric_pills("he scored 90 points", rows)
        assert "orikta-metric" not in out

    def test_decimal_percentile_supported(self):
        rows = metric_rows_from_tables(self.TABLE)
        out = metric_pills("Duels Won % — 90.4p solid.", rows)
        assert 'data-metric="Duels Won %"' in out

    def test_multi_column_table_row_data(self):
        table = (
            "| Metric | w | A (p) | B (p) |\n"
            "|---|---|---|---|\n"
            "| key passes per 90 | 0.08 | 86 | 100 |\n"
        )
        rows = metric_rows_from_tables(table)
        assert "A (p): 86" in rows["key passes per 90"]["data"]
        assert "B (p): 100" in rows["key passes per 90"]["data"]
        out = metric_pills("Key Passes per 90 — 100p leads.", rows)
        assert 'data-metric="key passes per 90"' in out

    def test_discover_inline_metrics_extracted(self):
        """discover's "Métriques clés" cells embed metrics as Name (XXp)."""
        table = (
            "| # | Player | Grade | Standout metrics |\n"
            "|---|---|---|---|\n"
            "| 1 | **J. Jacquet** | 67.2/100 | Blocks per 90 (95p) · Dribble Success % (90p) |\n"
            "| 2 | **J. Tarkowski** | 65.5/100 | Interceptions per 90 (100p) · Blocks per 90 (96p) |\n"
        )
        rows = metric_rows_from_tables(table)
        assert rows["blocks per 90"]["name"] == "Blocks per 90"
        assert "95p" in rows["blocks per 90"]["data"]
        assert rows["interceptions per 90"]["name"] == "Interceptions per 90"

    def test_discover_citation_becomes_pill_with_value(self):
        table = (
            "| # | Player | Standout metrics |\n"
            "|---|---|---|\n"
            "| 1 | **J. Jacquet** | Blocks per 90 (95p) |\n"
        )
        rows = metric_rows_from_tables(table)
        out = metric_pills("J. Jacquet mène en Blocks per 90 — 95p.", rows)
        assert 'data-metric="Blocks per 90"' in out
        assert 'data-value="95"' in out

    def test_grade_weights_not_parsed_as_metrics(self):
        """The grades table's "(w=0.25)" cells must not become metrics."""
        table = (
            "| Position | Score | Top drivers |\n"
            "|---|---|---|\n"
            "| CB | 57.9 | Duels Won % (w=0.25), Interceptions per 90 (w=0.22) |\n"
        )
        rows = metric_rows_from_tables(table)
        assert "duels won % (w" not in rows
        assert "duels won %" not in rows or "w=" not in rows["duels won %"]["name"]
