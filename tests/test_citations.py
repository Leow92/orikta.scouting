# tests/test_citations.py
#
# Unit tests for ui/citations.py — the unified citation layer: `Metric — XXp`
# citations (in the answer layer AND the tool reports) become pills linked to
# the report's table rows.

from __future__ import annotations

from ui.citations import (
    split_answer, SEPARATOR, metric_rows_from_tables, metric_pills,
    render_citation_tokens, apply_citations,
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

    def test_comma_decimal_percentile_supported(self):
        """French narratives localize "96.5p" into "96,5p" — must pill too,
        with data-value normalized to dots for the client's row matching."""
        rows = metric_rows_from_tables(self.TABLE)
        out = metric_pills("Duels Won % — 90,4p solide.", rows)
        assert 'data-metric="Duels Won %"' in out
        assert 'data-value="90.4"' in out
        assert "90,4p" in out              # label keeps the written wording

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


# ---------------------------------------------------------------------------
# Citation tokens — the unbreakable grammar: the LLM names the metric,
# the renderer builds the pill from the deterministic table row.
# ---------------------------------------------------------------------------
class TestCitationTokens:

    TABLE = (
        "| Metric | Per90 | Percentile |\n"
        "|---|---|---|\n"
        "| Goals per 90 | 0.598 | 96.5 |\n"
        "| Duels Won % | 0.435 | 1.4 |\n"
    )

    def test_percentiles_captured_from_table(self):
        rows = metric_rows_from_tables(self.TABLE)
        assert rows["goals per 90"]["percentiles"] == ["96.5"]
        assert rows["duels won %"]["percentiles"] == ["1.4"]

    def test_token_becomes_pill_with_table_value(self):
        """The pill's name AND percentile come from the table — the LLM
        never writes a value, so citations cannot drift from the data."""
        rows = metric_rows_from_tables(self.TABLE)
        out = render_citation_tokens("Il mène en [[Goals per 90]].", rows)
        assert 'class="orikta-metric"' in out
        assert 'data-metric="Goals per 90"' in out
        assert "Goals per 90 — 96.5p" in out          # value from the table
        assert 'data-value="96.5"' in out
        assert "[[" not in out and "]]" not in out

    def test_unknown_token_degrades_to_plain_text(self):
        rows = metric_rows_from_tables(self.TABLE)
        out = render_citation_tokens("Voir [[Some Invented Metric]].", rows)
        assert "orikta-metric" not in out
        assert "[[" not in out                          # brackets dropped
        assert "Some Invented Metric" in out            # name kept readable

    def test_compare_table_shows_both_percentiles(self):
        """Compare tables carry one percentile per player — the pill label
        shows both, the row stays the ground truth."""
        table = (
            "| Metric | A (p) | B (p) |\n"
            "|---|---|---|\n"
            "| Key Passes per 90 | 86 | 100 |\n"
        )
        rows = metric_rows_from_tables(table)
        assert rows["key passes per 90"]["percentiles"] == ["86", "100"]
        out = render_citation_tokens("Créatif en [[Key Passes per 90]].", rows)
        assert "Key Passes per 90 — 86p/100p" in out

    def test_no_tokens_no_rows_unchanged(self):
        assert render_citation_tokens("plain text") == "plain text"
        rows = metric_rows_from_tables(self.TABLE)
        assert render_citation_tokens("plain text", rows) == "plain text"

    def test_apply_citations_dispatches_by_grammar(self):
        """Tokens take the token path; legacy `Metric — XXp` prose
        (stored history) takes the regex path."""
        rows = metric_rows_from_tables(self.TABLE)
        tok = apply_citations("Il mène en [[Goals per 90]].", rows)
        assert 'data-metric="Goals per 90"' in tok
        legacy = apply_citations("Goals per 90 — 96.5p solide.", rows)
        assert 'data-metric="Goals per 90"' in legacy
        assert "96.5p" in legacy

    def test_value_token_after_pill_folded(self):
        """Models write "[[G+A per 90]] is [[98.3p]]" despite the prompt —
        the stray value folds into the pill, no duplicate number shown."""
        rows = metric_rows_from_tables(self.TABLE)
        out = render_citation_tokens(
            "His [[Goals per 90]] is [[96.5p]], the highest.", rows)
        assert "Goals per 90 — 96.5p" in out
        assert out.count("96.5p") == 1            # value appears once (in pill)
        assert "[[" not in out

    def test_value_token_before_pill_folded(self):
        """Reversed misuse "[[98.3p]] [[G+A per 90]]" — value folds too."""
        rows = metric_rows_from_tables(self.TABLE)
        out = render_citation_tokens(
            "leverages his [[96.5p]] [[Goals per 90]] output.", rows)
        assert "Goals per 90 — 96.5p" in out
        assert out.count("96.5p") == 1
        assert "[[" not in out

    def test_standalone_value_token_plain_text(self):
        """A value token not adjacent to a pill stays as plain text —
        it may be the only carrier of that number."""
        rows = metric_rows_from_tables(self.TABLE)
        out = render_citation_tokens("both sit at [[96.5p]] this season.", rows)
        assert "96.5p" in out
        assert "orikta-metric" not in out

    def test_paren_wrapped_duplicate_value_folded(self):
        """discover-style inline format copied into prose: "[[Blocks per 90]]
        (95p)" — the pill already shows 95p, and the closing paren must not
        survive as a stray ")"."""
        rows = metric_rows_from_tables(self.TABLE)
        out = render_citation_tokens(
            "remarquables en [[Goals per 90]] (96.5p) et [[Duels Won %]].", rows)
        assert "Goals per 90 — 96.5p" in out
        assert out.count("96.5p") == 1
        assert ")" not in out.replace("Duels", "")   # no stray paren
        assert "[[" not in out

    def test_bare_duplicate_value_folded(self):
        """Models write the pill's value WITHOUT the "p" suffix right after
        the token ("[[Duels Won %]] at 7.7 is abysmal") — the pill already
        renders the value, the bare duplicate must fold too."""
        rows = metric_rows_from_tables(self.TABLE)
        out = render_citation_tokens(
            "His [[Duels Won %]] at 1.4 is abysmal.", rows)
        assert "Duels Won % — 1.4p" in out
        assert "at 1.4" not in out             # bare duplicate folded
        assert "is abysmal" in out              # sentence tail preserved
        assert "[[" not in out

    def test_bare_value_different_number_kept(self):
        """A bare number after a pill that is NOT the pill's value is real
        content — never stripped."""
        rows = metric_rows_from_tables(self.TABLE)
        out = render_citation_tokens(
            "His [[Goals per 90]] came with 42 goals total.", rows)
        assert "42" in out

    def test_no_raw_brackets_even_without_rows(self):
        """Table parsing failure must never leak raw [[...]] to the user."""
        out = render_citation_tokens("His [[Goals per 90]] is [[96.5p]].", {})
        assert "[[" not in out and "]]" not in out
        assert "Goals per 90" in out and "96.5p" in out
        assert "orikta-metric" not in out


# ---------------------------------------------------------------------------
# Value pills — non-percentile rows (market value, presentation fields)
# ---------------------------------------------------------------------------
class TestValuePills:

    # Labels are bold in the real tool tables (analyze presentation,
    # compare at-a-glance) — parsing must strip the emphasis.
    ANALYZE_TABLE = (
        "| Field | Value |\n"
        "|---|---|\n"
        "| **Position** | Striker |\n"
        "| **Market value** | €12.5M (Transfermarkt, June 2025) |\n"
    )

    ANALYZE_TABLE_FR = (
        "| Field | Value |\n"
        "|---|---|\n"
        "| **Valeur marchande** | €12.5M (Transfermarkt, juin 2025) |\n"
    )

    COMPARE_TABLE = (
        "| Field | N. Pays | J. Ayari |\n"
        "|---|---|---|\n"
        "| **Market value** | €12.5M (Transfermarkt, June 2025) | €8.2M (Transfermarkt, May 2025) |\n"
        "| **Position** | ST | CM |\n"
    )

    def test_values_captured_from_field_value_table(self):
        rows = metric_rows_from_tables(self.ANALYZE_TABLE)
        assert rows["market value"]["values"] == ["€12.5M"]
        assert rows["market value"]["percentiles"] == []

    def test_market_value_pill_shows_amount(self):
        rows = metric_rows_from_tables(self.ANALYZE_TABLE)
        out = render_citation_tokens(
            "His [[Market value]] makes him a bargain.", rows)
        assert "Market value — €12.5M" in out
        assert "[[" not in out
        assert 'data-metric="Market value"' in out

    def test_compare_pill_shows_both_amounts(self):
        rows = metric_rows_from_tables(self.COMPARE_TABLE)
        out = render_citation_tokens(
            "The [[Market value]] gap is significant.", rows)
        assert "Market value — €12.5M/€8.2M" in out

    def test_french_alias_cites_market_value(self):
        rows = metric_rows_from_tables(self.ANALYZE_TABLE)
        out = render_citation_tokens(
            "Sa [[valeur marchande]] est attractive.", rows)
        assert "Market value — €12.5M" in out

    def test_bold_labels_parsed_clean(self):
        """Real tool tables bold their labels ("**Market value**") — the
        row key and pill name must not keep the asterisks."""
        rows = metric_rows_from_tables(self.ANALYZE_TABLE)
        assert "market value" in rows
        assert rows["market value"]["name"] == "Market value"

    def test_french_table_cited_with_french_name(self):
        rows = metric_rows_from_tables(self.ANALYZE_TABLE_FR)
        out = render_citation_tokens(
            "Sa [[Valeur marchande]] est attractive.", rows)
        assert "Valeur marchande — €12.5M" in out
        assert "[[" not in out

    def test_french_table_cited_with_english_token(self):
        """The prompt asks for English identifiers even over French
        tables — "Market value" must resolve to the "Valeur marchande"
        row."""
        rows = metric_rows_from_tables(self.ANALYZE_TABLE_FR)
        out = render_citation_tokens(
            "Sa [[Market value]] est attractive.", rows)
        assert "Valeur marchande — €12.5M" in out
        assert "[[" not in out

    def test_duplicate_amount_after_pill_folded(self):
        """Model writes the amount anyway ("[[Market value]] is €12.5M") —
        the pill already renders it, the duplicate must fold while the
        Transfermarkt attribution survives."""
        rows = metric_rows_from_tables(self.ANALYZE_TABLE)
        out = render_citation_tokens(
            "His [[Market value]] is €12.5M (Transfermarkt, June 2025).", rows)
        assert out.count("€12.5M") == 1
        assert "Transfermarkt" in out

    def test_text_values_stay_out_of_pill(self):
        """Non-numeric values ("Striker") never render in the pill — the
        pill keeps the bare name; trailing prose is untouched."""
        rows = metric_rows_from_tables(self.ANALYZE_TABLE)
        out = render_citation_tokens(
            "He is a [[Position]] by trade.", rows)
        assert "Position — Striker" not in out
        assert ">Position</span>" in out
        assert "by trade" in out

    def test_club_column_never_in_pill(self):
        """Per-player value rows (market_value tool): the pill shows the
        amount only — the club stays in the table row."""
        rows = metric_rows_from_tables(
            "| Player | Market value | Club |\n"
            "|---|---|---|\n"
            "| **L. Lacroix** | €800K (Transfermarkt, 03/12/2026) | Dijon FCO |\n"
        )
        out = render_citation_tokens("[[L. Lacroix]]", rows)
        assert "L. Lacroix — €800K" in out
        assert "Dijon FCO" not in out

    def test_percentile_rows_keep_values_empty(self):
        """Metric tables (Percentile columns) are untouched — pills keep
        the XXp grammar."""
        rows = metric_rows_from_tables(
            "| Metric | Per90 | Percentile |\n"
            "|---|---|---|\n"
            "| Duels Won % | 0.674 | 90.4 |\n"
        )
        assert rows["duels won %"]["values"] == []
        assert rows["duels won %"]["percentiles"] == ["90.4"]


# ---------------------------------------------------------------------------
# Per-player value tables (market_value tool) — name stutter & short names
# ---------------------------------------------------------------------------
class TestPerPlayerValuePills:

    TABLE = (
        "| Player | Market value | Club |\n"
        "|---|---|---|\n"
        "| **Kylian Mbappé** | €200M (Transfermarkt, 15/12/2026) | Real Madrid |\n"
        "| **Lamine Yamal** | €250M (Transfermarkt, 15/12/2026) | FC Barcelona |\n"
        "| **M. Olise** | €200M (Transfermarkt, 10/12/2026) | FC Bayern Munich |\n"
    )

    def rows(self):
        return metric_rows_from_tables(self.TABLE)

    def test_value_only_pill_after_name_mention(self):
        """The sentence already names the player ("Michael Olise's
        [[M. Olise]]") — the pill renders the value only, no name stutter."""
        out = render_citation_tokens(
            "Michael Olise's [[M. Olise]] leads the trio.", self.rows())
        assert "M. Olise — €200M" not in out
        assert "€200M" in out
        assert 'data-metric="M. Olise"' in out   # still clickable
        assert "leads the trio" in out

    def test_full_pill_when_name_not_in_prose(self):
        """No preceding mention → the full pill keeps the player's name."""
        out = render_citation_tokens(
            "The trio: [[Kylian Mbappé]], [[Lamine Yamal]] and [[M. Olise]].",
            self.rows())
        assert "Kylian Mbappé — €200M" in out
        assert "Lamine Yamal — €250M" in out
        assert "M. Olise — €200M" in out

    def test_short_name_resolves_via_unique_substring(self):
        """[[Mbappé]] (no diacritic-free full name) resolves to the unique
        "Kylian Mbappé" row."""
        out = render_citation_tokens(
            "[[Mbappé]] leads the list.", self.rows())
        assert "Kylian Mbappé — €200M" in out

    def test_ambiguous_short_name_does_not_resolve(self):
        """Two rows containing the same token → no resolution, plain text."""
        rows = metric_rows_from_tables(
            "| Player | Market value |\n"
            "|---|---|\n"
            "| **A. Smith** | €1M |\n"
            "| **B. Smith** | €2M |\n"
        )
        out = render_citation_tokens("[[Smith]] stays ambiguous.", rows)
        assert "orikta-metric" not in out
        assert "Smith" in out

    def test_degraded_market_value_token_stays_text(self):
        """[[Market value]] has no row in per-player tables — it degrades
        to plain text, never a wrong pill."""
        out = render_citation_tokens(
            "Kylian Mbappé's [[Market value]] is €200M.", self.rows())
        assert "orikta-metric" not in out
        assert "[[" not in out
