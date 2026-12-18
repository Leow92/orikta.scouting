"""
Tests for utils/llm_client.py — Mistral 5-series response handling.

Only pure helpers are tested (_extract_text, _is_reasoning_model); the
provider functions require live API clients and are covered by the
benchmark scripts.
"""
from __future__ import annotations
from types import SimpleNamespace

from utils.llm_client import _extract_text, _is_reasoning_model


class _ThinkChunk:
    """Mimics mistralai ThinkChunk: has .thinking, no .text."""
    def __init__(self, text):
        self.thinking = SimpleNamespace(text=text)


class _TextChunk:
    """Mimics mistralai TextChunk: has .text."""
    def __init__(self, text):
        self.text = text


class TestExtractText:
    def test_plain_string_passthrough(self):
        assert _extract_text('{"tool":"analyze"}') == '{"tool":"analyze"}'

    def test_chunk_list_joins_text_and_skips_thinking(self):
        content = [
            _ThinkChunk("I should return JSON with action analyze."),
            _TextChunk('{"tool":"analyze"'),
            _TextChunk(',"players":["Bellingham"]}'),
        ]
        assert _extract_text(content) == '{"tool":"analyze","players":["Bellingham"]}'

    def test_thinking_only_returns_empty(self):
        assert _extract_text([_ThinkChunk("reasoning only")]) == ""

    def test_empty_list(self):
        assert _extract_text([]) == ""

    def test_none_text_chunks_tolerated(self):
        assert _extract_text([_TextChunk(None), _TextChunk("ok")]) == "ok"

    def test_unexpected_type_stringified(self):
        assert _extract_text(42) == "42"


class TestIsReasoningModel:
    def test_mistral_5_series(self):
        assert _is_reasoning_model("mistral-5-nano")
        assert _is_reasoning_model("mistral-5-flash")

    def test_older_models(self):
        assert not _is_reasoning_model("ministral-14b-2512")
        assert not _is_reasoning_model("mistral-small-2506")
        assert not _is_reasoning_model("mistral-medium-2508")

    def test_empty(self):
        assert not _is_reasoning_model("")
        assert not _is_reasoning_model(None)
