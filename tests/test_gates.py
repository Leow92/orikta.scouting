"""
Tests for the pre-pipeline Jev + cfar gates — fully offline.

The manifest is built synthetically with cfar itself (no network), the Jev
client is mocked, and the fail-open contract is asserted: an unavailable
gate must never block or skip anything.
"""
from __future__ import annotations
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import agents.gates as gates
from agents.gates import GateDecision, check_rewrite, check_scope
from utils.jev_client import JevError


def _build_manifests(tmp_path, routes=("out_of_scope",), pfa=0.02):
    """Synthetic per-route manifests with a graded H0 ramp (offline)."""
    from cfar import MultiRouteCalibrator
    thresholds = {}
    for r in routes:
        h0 = {r: [round(0.01 + 0.0006 * i, 6) for i in range(60)]}
        ev = MultiRouteCalibrator(target_pfa=pfa).calibrate(h0)
        ev.save_manifest(str(tmp_path / f"gate_{r}.json"))
        thresholds[r] = ev.manifest.routes[r].threshold
    return thresholds


def _use_manifests(tmp_path, monkeypatch, routes=("out_of_scope",)):
    """Point the runtime at the synthetic per-route manifests."""
    monkeypatch.setattr(gates, "MANIFEST_PATHS", {
        r: tmp_path / f"gate_{r}.json" for r in routes})
    gates.reset_for_tests()


class TestFailOpen:
    def test_missing_manifest_fail_open(self, monkeypatch):
        monkeypatch.setattr(gates, "MANIFEST_PATHS", {
            "out_of_scope": Path("/nonexistent.json"),
            "rewrite_skip": Path("/nonexistent.json"),
        })
        gates.reset_for_tests()
        decision = check_scope("Who will win the Champions League?")
        assert decision.fires is False
        assert decision.score is None

    def test_jev_error_fail_open(self, monkeypatch, tmp_path):
        # Build a real manifest so the gate loads, then break the scorer
        _build_manifests(tmp_path)
        _use_manifests(tmp_path, monkeypatch)

        def boom(text, instructions, **kwargs):
            raise JevError("api down")
        monkeypatch.setattr(gates, "jev_noul", boom)
        decision = check_scope("Analyze Bellingham")
        assert decision.fires is False
        assert decision.score is None


class TestThresholdLogic:
    def _manifest(self, tmp_path, monkeypatch):
        thresholds = _build_manifests(tmp_path)
        _use_manifests(tmp_path, monkeypatch)
        return thresholds["out_of_scope"]

    def test_score_above_threshold_fires(self, tmp_path, monkeypatch):
        thr = self._manifest(tmp_path, monkeypatch)
        monkeypatch.setattr(gates, "jev_noul", lambda t, i, **k: (min(0.99, thr + 0.1), {}))
        decision = check_scope("junk query")
        assert decision.fires is True
        assert decision.score is not None

    def test_score_below_threshold_passes(self, tmp_path, monkeypatch):
        thr = self._manifest(tmp_path, monkeypatch)
        monkeypatch.setattr(gates, "jev_noul", lambda t, i, **k: (max(0.001, thr - 0.05), {}))
        decision = check_scope("Analyze Bellingham")
        assert decision.fires is False

    def test_unknown_route_fail_open(self, tmp_path, monkeypatch):
        # MANIFEST_PATHS has only out_of_scope; rewrite_skip is unknown
        self._manifest(tmp_path, monkeypatch)
        monkeypatch.setattr(gates, "jev_noul", lambda t, i, **k: (0.99, {}))
        decision = check_rewrite("anything")
        assert decision.fires is False
        assert decision.score is None

    def test_corrupt_manifest_isolation(self, tmp_path, monkeypatch):
        # Per-route files: a corrupt rewrite_skip manifest disables only
        # that gate — the scope gate stays armed.
        thresholds = _build_manifests(
            tmp_path, routes=("out_of_scope", "rewrite_skip"))
        (tmp_path / "gate_rewrite_skip.json").write_text("{not json")
        _use_manifests(tmp_path, monkeypatch,
                       routes=("out_of_scope", "rewrite_skip"))
        thr = thresholds["out_of_scope"]
        monkeypatch.setattr(gates, "jev_noul", lambda t, i, **k: (min(0.99, thr + 0.1), {}))
        assert check_scope("junk query").fires is True
        rw = check_rewrite("anything")
        assert rw.fires is False
        assert rw.score is None


class TestBlockedMessage:
    def test_english(self):
        msg = gates.blocked_message("Who will win the Champions League?")
        assert "football scouting assistant" in msg

    def test_french_detected(self):
        msg = gates.blocked_message("Qui est le meilleur buteur de la Ligue 1 ?")
        assert "scouting" in msg.lower() or "football" in msg.lower()


class TestDatasetIntegrity:
    """The calibration/held-out contract cfar enforces at validation time."""

    def test_no_overlap_within_route(self):
        from evals.gate_datasets import (gate_datasets, heldout_text_plan,
                                          split_calibrate_heldout)
        plan = heldout_text_plan()
        for route, classes in gate_datasets().items():
            for cls, entries in classes.items():
                cal, held = split_calibrate_heldout(entries, plan)
                assert not set(cal) & set(held), f"{route}.{cls} overlap"

    def test_no_overlap_across_routes(self):
        """cfar's manifest-wide check counts cross-route matches: a text
        calibrated in one route must never be held-out in another."""
        from evals.gate_datasets import (gate_datasets, heldout_text_plan,
                                          split_calibrate_heldout)
        plan = heldout_text_plan()
        cal_texts, held_texts = set(), set()
        for route, classes in gate_datasets().items():
            for cls, entries in classes.items():
                cal, held = split_calibrate_heldout(entries, plan)
                cal_texts |= set(cal)
                held_texts |= set(held)
        assert not cal_texts & held_texts

    def test_heldout_sizes(self):
        """Conclusive validation needs n>=72 held-out per route (plan_pfa)."""
        from evals.gate_datasets import (gate_datasets, heldout_text_plan,
                                          split_calibrate_heldout)
        plan = heldout_text_plan()
        for route, classes in gate_datasets().items():
            cal, held = split_calibrate_heldout(classes["h0"], plan)
            assert len(held) >= 72, f"{route} held-out too small: {len(held)}"

    def test_instructions_match_manifest(self):
        """The rendered template must be byte-identical to the prompt
        recorded in the production manifests — editing a template without
        recalibrating invalidates the thresholds."""
        import json
        for route, path in gates.MANIFEST_PATHS.items():
            recorded = json.loads(path.read_text())["routes"][route]["prompt"]
            assert recorded == gates.gate_instructions(route), (
                f"{route}: template drift — recalibrate "
                "(evals/calibrate_gates.py)")
