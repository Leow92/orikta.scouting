# evals/cfar_pilot/jev_client.py
#
# Hosted Jev score channel for the cfar tool-routing pilot.
#
# One Choice question named "tool" (six criteria, see tool_options.py)
# per request; the user query is the request `state`.  The per-tool
# probabilities in answers.tool.probabilities are the cfar score channel.
#
# Hard rules (pilot spec):
#   · JEV_MODEL is pinned — a response naming any other model is an error,
#     never a silent substitution.
#   · TYPESAFE_API_KEY comes from the environment and is never logged,
#     cached, or echoed in errors.
#   · The disk cache is shared across all six route scorers: one query →
#     one stored distribution, keyed by (model, adapter version, prompt
#     hash, query) — a prompt change invalidates every cached score.
#   · Retries are bounded and honor Retry-After on 429/5xx.

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()   # repo convention — TYPESAFE_API_KEY lives in .env

from tool_options import (ADAPTER_VERSION, CRITERIA, INSTRUCTIONS,  # noqa: E402
                          JEV_MODEL, prompt_hash)

ENDPOINT = "https://api.typesafe.ai/v1/systemone"
_TIMEOUT_S = 30
_MAX_RETRIES = 3
_SUM_TOL = 0.01          # probabilities must sum to ~1

_CACHE_DIR = Path(__file__).parent / "cache"

# usage accounting for the pilot report (token usage is a required metric)
usage = {"calls": 0, "failures": 0, "input_tokens": 0, "output_tokens": 0}


class JevError(RuntimeError):
    """Raised for any validation or transport failure.  Never carries the
    API key."""


# ------------------------------------------------------------------ #
# Disk cache — shared by all route scorers                            #
# ------------------------------------------------------------------ #
def _cache_path(query: str) -> Path:
    key = hashlib.sha256(
        f"{JEV_MODEL}|{ADAPTER_VERSION}|{prompt_hash()}|{query}".encode()
    ).hexdigest()
    return _CACHE_DIR / f"{key}.json"


def _cache_get(query: str) -> dict[str, float] | None:
    p = _cache_path(query)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _cache_put(query: str, probs: dict[str, float]) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(query).write_text(json.dumps(probs, sort_keys=True))


# ------------------------------------------------------------------ #
# Response validation                                                 #
# ------------------------------------------------------------------ #
def _validate_probs(probs: dict) -> dict[str, float]:
    """Exact option set, finite values in [0,1], sum ≈ 1."""
    expected = set(CRITERIA)
    if set(probs) != expected:
        raise JevError(
            f"option set mismatch: got {sorted(probs)}, want {sorted(expected)}"
        )
    out: dict[str, float] = {}
    for name, v in probs.items():
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise JevError(f"non-numeric probability for {name!r}") from None
        if v != v or v in (float("inf"), float("-inf")) or not (0.0 <= v <= 1.0):
            raise JevError(f"probability for {name!r} outside [0,1]: {v}")
        out[name] = v
    if abs(sum(out.values()) - 1.0) > _SUM_TOL:
        raise JevError(f"probabilities sum to {sum(out.values()):.4f}, expected ~1")
    return out


def _parse_response(payload: dict) -> dict[str, float]:
    """Validate the model pin and extract answers.tool.probabilities."""
    model = payload.get("model")
    if model != JEV_MODEL:
        raise JevError(f"model mismatch: response says {model!r}, pinned {JEV_MODEL!r}")
    answers = payload.get("answers")
    if not isinstance(answers, dict) or "tool" not in answers:
        raise JevError("response has no answers.tool")
    ans = answers["tool"]
    if not isinstance(ans, dict) or "probabilities" not in ans:
        raise JevError("answers.tool has no probabilities")
    u = payload.get("usage") or {}
    usage["input_tokens"] += int(u.get("input_tokens") or 0)
    usage["output_tokens"] += int(u.get("output_tokens") or 0)
    return _validate_probs(ans["probabilities"])


# ------------------------------------------------------------------ #
# Hosted call — one request per query (state = query)                 #
# ------------------------------------------------------------------ #
def _post(query: str, api_key: str) -> dict[str, float]:
    payload = {
        "model": JEV_MODEL,
        "state": query,
        "questions": {
            "tool": {
                "type": "choice",
                "instructions": INSTRUCTIONS,
                "criteria": CRITERIA,
            }
        },
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    last_err = ""
    for attempt in range(_MAX_RETRIES):
        usage["calls"] += 1
        try:
            resp = requests.post(ENDPOINT, json=payload,
                                 headers=headers, timeout=_TIMEOUT_S)
        except requests.RequestException as e:
            last_err = f"transport error: {type(e).__name__}"
        else:
            if resp.status_code == 200:
                return _parse_response(resp.json())
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}"
                retry_after = resp.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else 2.0 ** attempt
                except ValueError:
                    delay = 2.0 ** attempt
                time.sleep(min(delay, 30))
                continue
            raise JevError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        time.sleep(2.0 ** attempt)
    usage["failures"] += 1
    raise JevError(f"hosted Jev call failed after {attempt + 1} attempts: {last_err}")


# ------------------------------------------------------------------ #
# Public API — the ScoreFn back-end                                   #
# ------------------------------------------------------------------ #
def score_queries(queries: list[str], use_cache: bool = True) -> list[dict[str, float]]:
    """Full tool distributions for each query, cache-first.
    Raises JevError if TYPESAFE_API_KEY is unset."""
    api_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not api_key:
        raise JevError("TYPESAFE_API_KEY is not set in the environment")

    out: list[dict[str, float]] = []
    for q in queries:
        if use_cache:
            cached = _cache_get(q)
            if cached is not None:
                out.append(cached)
                continue
        probs = _post(q, api_key)
        if use_cache:
            _cache_put(q, probs)
        out.append(probs)
    return out


def make_route_scorer(tool: str, use_cache: bool = True):
    """cfar ScoreFn for one route: the tool's probability per query.
    All six scorers share the same response cache — one query is scored
    once, every route reads the same distribution."""
    def scorer(texts: list[str]) -> list[float]:
        return [probs[tool] for probs in score_queries(texts, use_cache=use_cache)]
    scorer.__name__ = f"jev_{tool}"
    return scorer
