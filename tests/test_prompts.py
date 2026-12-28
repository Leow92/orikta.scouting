# tests/test_prompts.py
#
# Regression guard for the citation-critical rules in the LLM prompts.
# The prompts are flat, self-contained, versioned artifacts — this test
# catches drift: if a rule disappears or a template stops rendering, the
# citation layer (pills, row links, source panel) silently breaks.

from __future__ import annotations
import pytest

from prompts.lang import lang_constraint
from prompts.render import render

# Rules the citation layer depends on — present in BOTH narrative prompts.
NARRATIVE_RULES = [
    "[[Metric Name]]",                                         # token format
    "Keep metric names EXACTLY as written in the data (English identifiers)",
    "Never write percentile numbers yourself",                # values come from data
    "XXp means the player outperforms XX% of peers",          # percentile def
    "No metaphors",                                            # anti-slop tone
    "Professional Football Scout",                             # role block
]

# Rules the answer layer's metric pills depend on — same grammar as the
# narrative prompts: one citation system everywhere.
ANSWER_RULES = [
    "[[Metric Name]]",
    "A token contains ONLY the metric name",                 # no values in tokens
    "Never write the percentile value yourself",             # the token renders it
    "Every backing point MUST carry at least one metric citation",
    "English identifiers",
    "NOT percentages or success rates",                       # percentile reading
    "A light title: `### `",                                   # ### title format
    "Scale with the question",                                 # flexible depth
]


def _player_prompt(language: str = "English") -> str:
    return render(
        "player_summary_v0.3.j2",
        season=2026, team="Marseille", league="Ligue 1",
        presentation_md="profile", scout_pct_only_md="metrics",
        trend_block_md="trends", language=language,
    )


def _compare_prompt(language: str = "English") -> str:
    return render(
        "comparison_deep_v0.3.j2",
        A_name="A. Player", A_season=2026, A_team="T1", A_league="L1",
        B_name="B. Player", B_season=2026, B_team="T2", B_league="L1",
        role_label="FWD", grade_winner="A. Player",
        grade_A=68.0, grade_B=67.0, style_influence=0.20,
        style_label="Positional / High Possession", similarity_0_100=98.6,
        aligned_diff_md="diffs", trend_md_A="up", trend_md_B="down",
        language=language,
    )


def _answer_prompt() -> str:
    return render(
        "answer_v0.3.j2",
        user_query="Who is better?",
        sources="## Source 1 — analyze\nreport",
    )


class TestNarrativePromptRules:

    @pytest.mark.parametrize("rule", NARRATIVE_RULES)
    def test_player_summary_has_rule(self, rule):
        assert rule in _player_prompt()

    @pytest.mark.parametrize("rule", NARRATIVE_RULES)
    def test_comparison_deep_has_rule(self, rule):
        assert rule in _compare_prompt()

    @pytest.mark.parametrize("rule", ANSWER_RULES)
    def test_answer_prompt_has_rule(self, rule):
        assert rule in _answer_prompt()

    def test_french_render_keeps_metric_carveout(self):
        """The French language constraint must exempt metric names —
        otherwise French narratives translate them and the metric pills
        stop linking to the report tables."""
        for prompt in (_player_prompt("Français"), _compare_prompt("Français")):
            assert "except metric names" in prompt
            assert "EXACTLY as written in the data" in prompt

    def test_lang_constraint_carveout(self):
        fr = lang_constraint("Français")
        assert "except metric names" in fr
        assert "EXACTLY as written in the data" in fr
        en = lang_constraint("English")
        assert "ENTIRE answer in **English**" in en

    def test_prompts_render_nonempty(self):
        for p in (_player_prompt(), _compare_prompt(), _answer_prompt()):
            assert len(p) > 500
