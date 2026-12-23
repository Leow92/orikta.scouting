# tests/test_run_evals.py
#
# Unit tests for the golden-eval assertion engine (evals/run_evals.py).
# The visible-output check enforces final_answer selection semantics:
# expected markers present, in order, and NO unexpected markers.

from __future__ import annotations

from evals.run_evals import MARKERS, _check_case


def _case(visible=None, **expect):
    exp = {"actions": [], "language": "en"}
    if visible is not None:
        exp["visible"] = visible
    exp.update(expect)
    return {"id": "t", "query": "q", "expect": exp}


def _resp(*actions):
    return "\n\n---\n\n".join(MARKERS[a] for a in actions)


class TestVisibleOutputs:

    def test_all_expected_present_passes(self):
        failures = _check_case(_case(visible=["analyze"]), [], _resp("analyze"), "English")
        assert failures == []

    def test_missing_output_fails(self):
        failures = _check_case(
            _case(visible=["analyze", "compare"]), [], _resp("analyze"), "English")
        assert any("missing" in f for f in failures)

    def test_unexpected_output_fails(self):
        """An unselected observation leaking into the deliverable is a
        protocol violation — the eval must reject it."""
        failures = _check_case(
            _case(visible=["analyze"]), [], _resp("discover", "analyze"), "English")
        assert any("unexpected" in f for f in failures)

    def test_order_sensitive(self):
        failures = _check_case(
            _case(visible=["analyze", "discover"]),
            [], _resp("discover", "analyze"), "English")
        assert any("out of order" in f for f in failures)

    def test_multi_deliverable_order_preserved(self):
        failures = _check_case(
            _case(visible=["discover", "analyze"]),
            [], _resp("discover", "analyze"), "English")
        assert failures == []

    def test_no_visible_key_skips_check(self):
        failures = _check_case(_case(), [], _resp("analyze"), "English")
        assert failures == []

    def test_empty_visible_rejects_any_output(self):
        failures = _check_case(_case(visible=[]), [], _resp("analyze"), "English")
        assert any("unexpected" in f for f in failures)
