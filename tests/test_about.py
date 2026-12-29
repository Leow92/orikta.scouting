"""
Tests for the public /about page support:
  - GET /api/about/stats is public (no auth), returns non-sensitive
    aggregates only — no users, no query texts, no token counts.
  - telemetry.public_stats() shape and fail-silence.
"""
from __future__ import annotations
import pytest
from fastapi.testclient import TestClient

import server
from utils import telemetry


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "QA_USER", "leonard")
    monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
    monkeypatch.setattr(server, "SESSION_SECRET", "test-secret")
    monkeypatch.setenv("ORIKTA_TELEMETRY_DB", str(tmp_path / "t.db"))
    return TestClient(server.app)


class TestAboutStatsEndpoint:
    def test_public_without_auth(self, client):
        """No session cookie needed — the about page is public."""
        r = client.get("/api/about/stats")
        assert r.status_code == 200
        body = r.json()
        assert set(body) == {"queries_served", "avg_latency_ms",
                             "days_in_production"}
        assert isinstance(body["queries_served"], int)
        assert body["queries_served"] >= 0

    def test_no_sensitive_fields(self, client):
        """The payload must never carry users, texts or token counts."""
        body = client.get("/api/about/stats").json()
        joined = " ".join(body).lower()
        for forbidden in ("user", "query", "token", "prompt", "email"):
            assert forbidden not in joined

    def test_about_page_served(self, client):
        r = client.get("/about.html")
        assert r.status_code == 200
        assert "orikta.scouting" in r.text


class TestPublicStats:
    def test_shape(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ORIKTA_TELEMETRY_DB", str(tmp_path / "t.db"))
        telemetry.record_query("Analyze Bellingham", exit_reason="done",
                               total_latency_ms=1500.0)
        stats = telemetry.public_stats()
        assert set(stats) == {"queries_served", "avg_latency_ms",
                              "days_in_production"}
        assert stats["queries_served"] >= 0
        assert stats["days_in_production"] >= 0

    def test_fail_silent_on_unreadable_db(self, monkeypatch):
        monkeypatch.setenv("ORIKTA_TELEMETRY_DB",
                           "/nonexistent-dir/telemetry.db")
        stats = telemetry.public_stats()
        assert stats == {"queries_served": 0, "avg_latency_ms": 0.0,
                         "days_in_production": 0}
