"""
Pool-consistency tests (second external review, item 3).

One shared pool function with the same page limit in every tool — done
when analyze and compare give a player identical percentiles. The
property follows structurally: same pool function + same limit + same
build_scout_df = identical percentiles for the same player.

Failing-test-first: written BEFORE the fix — the tools fetched pools
with different page limits (analyze 50-or-5, compare 5, grade 5).
"""
from __future__ import annotations
import inspect

import pytest

import tools.analyze
import tools.compare
import tools.grade
import utils.api_football as api_football


class TestSharedPool:
    def test_get_league_pool_exists_with_fixed_limit(self, monkeypatch):
        """The shared pool function delegates to get_league_players with
        ONE fixed limit — the same for every caller."""
        assert hasattr(api_football, "get_league_pool"), (
            "utils.api_football.get_league_pool does not exist — tools "
            "fetch pools with ad-hoc page limits")
        calls: list[int] = []

        def fake_get_league_players(league_id, season, max_pages=5):
            calls.append(max_pages)
            return [{"player": {"id": 1}, "statistics": []}]

        monkeypatch.setattr(api_football, "get_league_players",
                            fake_get_league_players)
        api_football.get_league_pool(39, 2026)
        assert calls == [api_football.POOL_MAX_PAGES], (
            f"get_league_pool must fetch with POOL_MAX_PAGES="
            f"{api_football.POOL_MAX_PAGES}, got {calls}")

    def test_all_tools_use_the_shared_pool(self):
        """analyze, compare and grade must fetch percentile pools through
        get_league_pool — no ad-hoc get_league_players calls with
        tool-specific page limits."""
        for mod in (tools.analyze, tools.compare, tools.grade):
            src = inspect.getsource(mod)
            assert "get_league_pool(" in src, (
                f"{mod.__name__} does not use the shared get_league_pool")
            assert "get_league_players(" not in src, (
                f"{mod.__name__} still fetches pools directly with an "
                f"ad-hoc page limit")
