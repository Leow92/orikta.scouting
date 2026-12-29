# agents/gates.py
#
# Runtime pre-pipeline gates, calibrated with cfar (config/gate_*.json)
# and scored with Jev's native Noul probability channel.
#
#   out_of_scope  — fires = BLOCK the query before the router loop.
#   rewrite_skip  — fires = SKIP the follow-up rewriter (message is a
#                   complete standalone question).
#
# Both gates FAIL OPEN: a missing manifest, a missing API key, or a Jev
# outage degrades to the ungated pipeline (the status quo), never to a
# bricked app.  Thresholds are only valid for the exact scorer prompt +
# model recorded in the manifest — changing either requires recalibration
# (evals/calibrate_gates.py).

from __future__ import annotations
import os
import time
from dataclasses import dataclass
from pathlib import Path

from cfar import RuntimeGate

import utils.pipeline_log as pipeline_log
import utils.telemetry as telemetry
from utils.jev_client import JEV_MODEL, JevError, jev_noul

# One manifest file per gate route — each is a self-contained cfar
# CalibrationManifest (threshold, prompt, scorer identity, calibration
# samples) so either gate can be recalibrated or inspected on its own.
MANIFEST_PATHS = {
    "out_of_scope": Path(__file__).resolve().parent.parent / "config" / "gate_out_of_scope.json",
    "rewrite_skip": Path(__file__).resolve().parent.parent / "config" / "gate_rewrite_skip.json",
}

# Versioned scorer-instruction templates, one per gate — the same
# convention as the router/answer prompts.  The rendered text is part of
# the calibrated artifact: the manifest records it and cfar verifies
# scorer identity at runtime, so editing a template requires
# recalibration (evals/calibrate_gates.py).
GATE_TEMPLATES = {
    "out_of_scope": "gate_out_of_scope_v0.6.j2",
    "rewrite_skip": "gate_rewrite_skip_v0.1.j2",
}

_instructions_cache: dict[str, str] = {}


def gate_instructions(route: str) -> str:
    """Render (and cache) a gate's scorer instruction template.

    Single source of truth for runtime AND calibration — the manifest's
    recorded prompt must stay byte-identical to this output.
    """
    if route not in _instructions_cache:
        from prompts.render import render
        _instructions_cache[route] = render(GATE_TEMPLATES[route])
    return _instructions_cache[route]

_FR_SIGNALS = ("analyser", "comparer", "joueur", "contre", "rapport",
               "évaluer", "evaluer", "profil", "note", "meilleur", "trouve",
               "qui ", "est-ce", "quelle", "garde", "milieu", "buteur")


@dataclass(frozen=True)
class GateDecision:
    route: str
    fires: bool
    score: float | None      # None = gate unavailable (fail-open)


_gates: dict[str, RuntimeGate | None] = {}


def _load_route(route: str) -> RuntimeGate | None:
    """Lazy per-route manifest load; None (fail-open) when absent or
    unreadable.  One unreadable file disables only its own gate."""
    if route in _gates:
        return _gates[route]
    path = MANIFEST_PATHS.get(route)
    if path is None:
        _gates[route] = None
        return None
    if not path.exists():
        pipeline_log.log(
            f"[gates] no manifest at {path} — {route} gate disabled (fail-open)",
            level="warning")
        _gates[route] = None
        return None
    try:
        gate = RuntimeGate.from_manifest(str(path))
        a = gate.manifest.routes[route]
        if a.prompt is not None and a.prompt != gate_instructions(route):
            pipeline_log.log(
                f"[gates] {route}: manifest prompt differs from runtime prompt — "
                "threshold is stale, recalibrate (evals/calibrate_gates.py)",
                level="warning")
        pipeline_log.log(f"[gates] {route} manifest loaded: "
                         f"threshold≥{a.threshold:.3f}")
        _gates[route] = gate
        return gate
    except Exception as e:
        pipeline_log.log(f"[gates] {route} manifest unreadable — "
                         f"gate disabled: {e}", level="warning")
        _gates[route] = None
        return None


def _check(route: str, text: str) -> GateDecision:
    """Score one text against its route's calibrated threshold."""
    gate = _load_route(route)
    if gate is None or route not in gate.manifest.routes:
        return GateDecision(route, fires=False, score=None)
    try:
        t0 = time.perf_counter()
        score, usage = jev_noul(text, gate_instructions(route),
                                return_usage=True)
        telemetry.record_llm_call(
            f"gate_{route}", JEV_MODEL,
            usage.get("input_tokens"), usage.get("output_tokens"),
            (time.perf_counter() - t0) * 1000)
    except JevError as e:
        # fail-open: an unavailable gate must never block or skip anything
        pipeline_log.log(f"[gates] {route} scorer unavailable — fail-open: {e}",
                         level="warning")
        return GateDecision(route, fires=False, score=None)
    # Independent decision per route: read the calibrated cutoff directly.
    # (RuntimeGate.evaluate is for competing routes and refuses partial
    # scoring in strict mode — wrong tool for single-route checks.)
    threshold = gate.manifest.routes[route].threshold
    return GateDecision(route, fires=score >= threshold, score=score)


def check_scope(query: str) -> GateDecision:
    """Should this query be blocked as out-of-scope before the pipeline?"""
    return _check("out_of_scope", query)


def check_rewrite(message: str) -> GateDecision:
    """Is this follow-up standalone, so the rewriter can be skipped?"""
    return _check("rewrite_skip", message)


def blocked_message(query: str) -> str:
    """User-facing refusal for scope-gated queries (mirrors the router's
    blocked text; language detected from the query itself)."""
    from agents.router import _default_blocked
    q = (query or "").lower()
    language = "Français" if any(s in q for s in _FR_SIGNALS) else "English"
    return _default_blocked(language)


def reset_for_tests() -> None:
    """Reload the manifests on next check (test isolation)."""
    _gates.clear()
    _instructions_cache.clear()
