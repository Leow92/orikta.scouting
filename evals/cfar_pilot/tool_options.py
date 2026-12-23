# evals/cfar_pilot/tool_options.py
#
# The six routing targets and the canonical Jev scorer prompt.
#
# The prompt (instructions + criteria) lives in a canonical versioned JSON
# file — prompts/tool_router_v0.1.json — the single source of truth, on
# the same pattern as the repo's .j2 prompt artifacts.  This module loads
# and validates it; nothing prompt-related is defined in code.
#
# Freeze discipline:
#   · the file's `version` field IS the adapter version — it keys the
#     response cache together with the file's content hash, so any edit
#     (even whitespace) invalidates every cached score;
#   · the content hash is recorded with the calibration manifest;
#   · changing the prompt after calibration requires a fresh held-out
#     split.

from __future__ import annotations

import hashlib
import json
from pathlib import Path

JEV_MODEL = "jev-1.16.0"          # pinned; never a moving alias

TOOLS = ["analyze", "compare", "similar", "discover", "shortlist", "trend"]

_PROMPT_FILE = Path(__file__).parent / "prompts" / "tool_router_v0.1.json"


def _load_prompt() -> dict:
    if not _PROMPT_FILE.exists():
        raise FileNotFoundError(f"canonical prompt missing: {_PROMPT_FILE}")
    data = json.loads(_PROMPT_FILE.read_text())
    if set(data.get("criteria", {})) != set(TOOLS):
        raise ValueError(
            f"prompt criteria must cover exactly {TOOLS}, "
            f"got {sorted(data.get('criteria', {}))}"
        )
    if not data.get("instructions") or not data.get("version"):
        raise ValueError("prompt file needs 'instructions' and 'version'")
    return data


_PROMPT = _load_prompt()

# the file's version field — bump it on any prompt change
ADAPTER_VERSION = _PROMPT["version"]
INSTRUCTIONS = _PROMPT["instructions"]
CRITERIA = _PROMPT["criteria"]


def options() -> list[str]:
    """The exact option set sent to Jev — order-stable."""
    return list(TOOLS)


def prompt_hash() -> str:
    """Stable hash of the canonical prompt FILE — any edit changes it.
    Recorded with the manifest; part of the cache key."""
    return hashlib.sha256(_PROMPT_FILE.read_bytes()).hexdigest()[:16]


def canonical_prompt_content() -> str:
    """The exact canonical prompt CONTENT handed to cfar (round-2
    blocker 7): sorted-JSON of the full prompt object, so cfar records
    the content itself — the file hash is recorded separately in the
    freeze manifest, never as a stand-in for the content."""
    return json.dumps(_PROMPT, sort_keys=True)
