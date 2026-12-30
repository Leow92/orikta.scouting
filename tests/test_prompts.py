# tests/test_prompts.py
#
# Regression guard for the citation-critical rules in the LLM prompts.
# The prompts are flat, self-contained, versioned artifacts — this test
# catches drift: if a rule disappears or a template stops rendering, the
# citation layer (pills, row links, source panel) silently breaks.
#
# Since the tool-narrative strip, the answer layer is the SINGLE writer:
# tools return data-only output, so only the answer prompt carries the
# citation grammar.

from __future__ import annotations
import pytest

from prompts.lang import lang_constraint
from prompts.render import render

# Rules the answer layer's metric pills depend on — one citation system
# everywhere, now that the answer layer is the only narrative writer.
ANSWER_RULES = [
    "[[Metric Name]]",
    "A token contains ONLY the metric name",                 # no values in tokens
    "Never write the percentile value yourself",             # the token renders it
    "MUST carry at least one metric citation",
    "English identifiers",
    "NOT percentages or success rates",                       # percentile reading
    "[Short title — 2-6 words]",                               # ### title format
    "Depth scales with the question",                          # flexible depth
    "You are the single writer",                               # tools are data-only
    "ceiling assessment",                                      # verdict (from the retired tool narratives)
    "Sign / Monitor / Reject",                                 # recruitment action
]


def _answer_prompt(language: str = "English") -> str:
    return render(
        "answer_v0.4.j2",
        user_query="Who is better?",
        sources="## Source 1 — analyze\n| Metric | Per90 | Percentile |\n|---|---|---|\n| Goals per 90 | 0.8 | 96.5p |",
        language=language,
    )


class TestAnswerPromptRules:

    @pytest.mark.parametrize("rule", ANSWER_RULES)
    def test_answer_prompt_has_rule(self, rule):
        assert rule in _answer_prompt()

    def test_answer_prompt_renders_sources(self):
        prompt = _answer_prompt()
        assert "Goals per 90" in prompt
        assert "Who is better?" in prompt


class TestLangConstraint:
    def test_carveout(self):
        fr = lang_constraint("Français")
        assert "except metric names" in fr
        assert "EXACTLY as written in the data" in fr
        en = lang_constraint("English")
        assert "ENTIRE answer in **English**" in en

    def test_answer_prompt_renders_nonempty(self):
        assert len(_answer_prompt()) > 500
