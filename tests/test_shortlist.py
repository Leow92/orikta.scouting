"""
Tests for tools/shortlist.py — storage CRUD and tool operations.

Each test runs against its own temporary database via the
ORIKTA_SHORTLIST_DB env override, so the suite never touches real data.
"""
from __future__ import annotations
import pytest

from tools.shortlist import (
    shortlist,
    get_shortlist,
    get_all_shortlists,
    VALID_OPERATIONS,
)


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ORIKTA_SHORTLIST_DB", str(tmp_path / "shortlists.db"))
    yield


class TestStorage:
    def test_add_and_view(self):
        md = shortlist("add", players=["R. Duval", "M. Ferrand"])
        assert "R. Duval" in md and "M. Ferrand" in md
        assert get_shortlist() == ["R. Duval", "M. Ferrand"]

    def test_add_deduplicates(self):
        shortlist("add", players=["R. Duval"])
        shortlist("add", players=["R. Duval", "K. Sorel"])
        assert get_shortlist() == ["R. Duval", "K. Sorel"]

    def test_save_order_preserved(self):
        shortlist("add", players=["A", "B", "C"])
        assert get_shortlist() == ["A", "B", "C"]

    def test_named_lists_are_independent(self):
        shortlist("add", players=["R. Duval"], list_name="strikers")
        shortlist("add", players=["M. Ferrand"], list_name="keepers")
        assert get_shortlist("strikers") == ["R. Duval"]
        assert get_shortlist("keepers") == ["M. Ferrand"]
        assert get_shortlist() == []

    def test_get_all_shortlists(self):
        shortlist("add", players=["A"], list_name="one")
        shortlist("add", players=["B", "C"], list_name="two")
        assert get_all_shortlists() == {"one": ["A"], "two": ["B", "C"]}

    def test_clear(self):
        shortlist("add", players=["A", "B"])
        md = shortlist("clear")
        assert "cleared" in md.lower()
        assert get_shortlist() == []

    def test_clear_only_targets_one_list(self):
        shortlist("add", players=["A"], list_name="one")
        shortlist("add", players=["B"], list_name="two")
        shortlist("clear", list_name="one")
        assert get_shortlist("one") == []
        assert get_shortlist("two") == ["B"]

    def test_view_empty(self):
        md = shortlist("view")
        assert "empty" in md.lower()

    def test_persistence_across_calls(self):
        shortlist("add", players=["R. Duval"])
        # a fresh process would re-open the same file; simulate by re-reading
        assert get_shortlist() == ["R. Duval"]


class TestToolContract:
    def test_invalid_operation(self):
        md = shortlist("delete", players=["A"])
        assert "⚠️" in md
        assert "add" in md and "view" in md and "clear" in md

    def test_add_without_players(self):
        md = shortlist("add", players=[])
        assert "⚠️" in md

    def test_blank_names_ignored(self):
        shortlist("add", players=["", "  ", "R. Duval"])
        assert get_shortlist() == ["R. Duval"]

    def test_default_list_name_fallback(self):
        shortlist("add", players=["A"], list_name="")
        assert get_shortlist("default") == ["A"]

    def test_valid_operations_constant(self):
        assert VALID_OPERATIONS == ("add", "view", "clear")

    def test_french_output(self):
        md = shortlist("add", players=["R. Duval"], language="Français")
        assert "Enregistrés" in md
        md = shortlist("view", language="Français")
        assert "joueur(s)" in md
