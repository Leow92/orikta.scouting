# tests/test_cfar_pilot.py
#
# Unit tests for the cfar pilot's Jev adapter — response validation,
# model pinning, cache keying.  All offline: payloads are mocked, no
# network, no API key.

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evals" / "cfar_pilot"))

from jev_client import (  # noqa: E402
    JevError, _cache_path, _parse_response, _validate_probs,
)
from tool_options import CRITERIA, JEV_MODEL, TOOLS, prompt_hash  # noqa: E402


def _probs(**over):
    base = {t: 1.0 / len(TOOLS) for t in TOOLS}
    base.update(over)
    s = sum(base.values())
    return {t: v / s for t, v in base.items()}


def _payload(model=JEV_MODEL, probs=None):
    return {
        "model": model,
        "answers": {"tool": {"type": "choice", "choice": "analyze",
                             "confidence": 0.9,
                             "probabilities": probs or _probs()}},
        "usage": {"input_tokens": 120, "output_tokens": 12},
    }


class TestModelPin:
    def test_pinned_model_accepted(self):
        out = _parse_response(_payload())
        assert set(out) == set(TOOLS)

    def test_wrong_model_is_hard_error(self):
        with pytest.raises(JevError, match="model mismatch"):
            _parse_response(_payload(model="jev-latest"))

    def test_missing_model_is_error(self):
        with pytest.raises(JevError):
            _parse_response({"answers": {}})


class TestProbValidation:
    def test_valid_distribution_passes(self):
        p = _validate_probs(_probs())
        assert abs(sum(p.values()) - 1.0) < 1e-9

    def test_option_set_mismatch_rejected(self):
        bad = _probs()
        bad.pop("trend")
        with pytest.raises(JevError, match="option set"):
            _validate_probs(bad)

    def test_out_of_range_rejected(self):
        bad = _probs()
        bad["analyze"] = 1.5          # no renormalization — trips range check
        with pytest.raises(JevError, match="outside \\[0,1\\]"):
            _validate_probs(bad)

    def test_non_finite_rejected(self):
        bad = _probs()
        bad["analyze"] = float("nan")
        with pytest.raises(JevError):
            _validate_probs(bad)

    def test_bad_sum_rejected(self):
        bad = {t: 0.05 for t in TOOLS}          # sums to 0.30
        with pytest.raises(JevError, match="sum"):
            _validate_probs(bad)


class TestResponseShape:
    def test_missing_tool_question_rejected(self):
        p = {"model": JEV_MODEL, "answers": {"other": {}}}
        with pytest.raises(JevError, match="answers.tool"):
            _parse_response(p)

    def test_missing_probabilities_rejected(self):
        p = {"model": JEV_MODEL,
              "answers": {"tool": {"type": "choice", "choice": "analyze"}}}
        with pytest.raises(JevError, match="probabilities"):
            _parse_response(p)


class TestCacheKey:
    def test_key_is_deterministic_and_query_sensitive(self):
        a = _cache_path("Who plays like Bellingham?")
        b = _cache_path("Who plays like Bellingham?")
        c = _cache_path("Who plays like Pedri?")
        assert a == b
        assert a != c

    def test_key_lives_in_pilot_cache_dir(self):
        p = _cache_path("x")
        assert p.parent.name == "cache"
        assert "cfar_pilot" in str(p)


class TestPromptFreeze:
    def test_prompt_loads_from_canonical_file(self):
        import tool_options as to
        assert to.ADAPTER_VERSION == "tool-router-v0.1"
        assert to._PROMPT_FILE.name == "tool_router_v0.1.json"

    def test_criteria_cover_exactly_the_six_tools(self):
        assert set(CRITERIA) == set(TOOLS)

    def test_prompt_hash_is_stable_and_file_sensitive(self):
        import tool_options as to
        h = prompt_hash()
        assert h == prompt_hash()
        assert len(h) == 16
        # the hash covers the file bytes — a whitespace edit changes it
        original = to._PROMPT_FILE.read_bytes()
        try:
            to._PROMPT_FILE.write_bytes(original + b"\n")
            assert prompt_hash() != h
        finally:
            to._PROMPT_FILE.write_bytes(original)
        assert prompt_hash() == h
