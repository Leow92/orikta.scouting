# tests/test_router_json_parse.py
#
# The orchestrator's JSON parser must tolerate the ways small reasoning
# models mangle output: code fences, surrounding prose, and truncation
# mid-object (thinking tokens exhausting the completion budget).

import pytest

from agents.router import _parse_llm_json


GOOD = ('{"thought": "ok", "action": "discover", '
        '"args": {"league": "Ligue 2"}, "language": "fr"}')


def test_clean_json():
    assert _parse_llm_json(GOOD)["action"] == "discover"


def test_fenced_json():
    assert _parse_llm_json(f"```json\n{GOOD}\n```")["action"] == "discover"


def test_prose_around_json():
    assert _parse_llm_json(f"Here is my decision:\n{GOOD}\nDone.")[
        "action"] == "discover"


def test_empty_and_junk():
    assert _parse_llm_json("") is None
    assert _parse_llm_json("no json here") is None
    assert _parse_llm_json("[]") is None          # not an object


def test_truncated_mid_string():
    cut = '{"thought": "cherche le gardien", "action": "final_an'
    result = _parse_llm_json(cut)
    assert result is not None
    assert result["action"] == "final_an"


def test_truncated_mid_object():
    cut = '{"thought": "ok", "args": {"league": "Ligue 2"'
    result = _parse_llm_json(cut)
    assert result is not None
    assert result["args"]["league"] == "Ligue 2"


def test_truncated_nested_with_dangling_comma():
    cut = '{"thought": "ok", "args": {"position": "goalkeeper",'
    result = _parse_llm_json(cut)
    assert result is not None
    assert result["args"]["position"] == "goalkeeper"


def test_truncated_after_colon_value_cut():
    cut = '{"action": "discover", "args": {"top_n": 1'
    result = _parse_llm_json(cut)
    assert result is not None
    assert result["action"] == "discover"


def test_contradicting_braces_rejected():
    assert _parse_llm_json('{"a": }]}') is None


def test_unicode_and_accents_survive():
    raw = '{"thought": "Mbappé → Ligue 2", "action": "discover"}'
    assert "Mbappé" in _parse_llm_json(raw)["thought"]
