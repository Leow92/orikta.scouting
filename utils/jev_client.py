# utils/jev_client.py
#
# Thin client for the Jev decision model (TypeSafe System One API).
# Jev returns typed decisions — Noul questions answer with a calibrated
# probability in [0, 1] (the native score channel cfar calibrates against).
# No text generation: this is the cheap, fast decision layer that gates
# the expensive LLM pipeline.
#
# The model is PINNED (jev-1.16.0, LTSafe): calibrated thresholds are only
# valid for the scoring configuration that produced them, so the model ID
# must not drift under the manifest. Bump it only together with a
# recalibration (evals/calibrate_gates.py).

from __future__ import annotations
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

JEV_MODEL = "jev-1.16.0"
JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
_TIMEOUT = 20          # seconds per attempt
_MAX_ATTEMPTS = 3      # 429/5xx retry budget


class JevError(RuntimeError):
    """Jev API call failed after retries."""


def _api_key() -> str:
    key = (os.getenv("TYPESAFE_API_KEY") or "").strip()
    if not key:
        raise JevError("TYPESAFE_API_KEY is not set")
    return key


def jev_noul(state: str, instructions: str, return_usage: bool = False):
    """Ask Jev a yes/no (Noul) question about `state`.

    Returns the calibrated P(yes) in [0, 1] — Jev's native probability
    channel. With return_usage=True, returns (probability, usage_dict)
    where usage_dict holds input_tokens / output_tokens when the API
    reports them. Raises JevError on transport/auth failures after
    retries; callers decide fail-open vs fail-closed.
    """
    payload = {
        "model": JEV_MODEL,
        "state": state,
        "questions": {
            "q": {"type": "noul", "instructions": instructions},
        },
    }
    headers = {
        "Authorization": f"Bearer {_api_key()}",
        "Content-Type": "application/json",
    }
    last_err: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            r = requests.post(JEV_ENDPOINT, headers=headers, json=payload,
                              timeout=_TIMEOUT)
            if r.status_code == 200:
                body = r.json()
                answer = (body.get("answers") or {}).get("q") or {}
                prob = answer.get("noul")
                if not isinstance(prob, (int, float)) or not 0.0 <= prob <= 1.0:
                    raise JevError(f"Jev returned no valid noul probability: {answer}")
                if return_usage:
                    usage = body.get("usage") or {}
                    return float(prob), {
                        "input_tokens": usage.get("input_tokens"),
                        "output_tokens": usage.get("output_tokens"),
                    }
                return float(prob)
            if r.status_code == 429 or r.status_code >= 500:
                last_err = JevError(f"Jev HTTP {r.status_code}: {r.text[:120]}")
                time.sleep(0.5 * attempt)   # honor transient load / rate limits
                continue
            raise JevError(f"Jev HTTP {r.status_code}: {r.text[:200]}")
        except requests.RequestException as e:
            last_err = JevError(f"Jev transport error: {e}")
            time.sleep(0.5 * attempt)
    raise JevError(f"Jev failed after {_MAX_ATTEMPTS} attempts: {last_err}")
