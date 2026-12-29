"""
Tests for usage telemetry — SQLite store, fail-silent contract, and the
owner-only admin endpoint. Fully offline: the store goes to a tmp path via
ORIKTA_TELEMETRY_DB, LLM calls are recorded directly.
"""
from __future__ import annotations
import os
import sqlite3

import pytest
from fastapi.testclient import TestClient

import server
import utils.telemetry as telemetry


@pytest.fixture(autouse=True)
def _tmp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ORIKTA_TELEMETRY_DB", str(tmp_path / "t.db"))
    yield


class TestStore:
    def test_record_and_aggregate(self):
        telemetry.set_current_user("leonard")
        telemetry.record_llm_call("router", "mistral-5-nano", 1200, 40, 850.0)
        telemetry.record_llm_call("answer", "mistral-small-2603", 9000, 700, 4200.0)
        telemetry.record_query("Analyze Bellingham", gates_fired="",
                               exit_reason="done", total_latency_ms=5100.0)
        telemetry.record_query("Who will win the CL?", gates_fired="out_of_scope",
                               exit_reason="blocked", total_latency_ms=300.0)

        agg = telemetry.aggregates(days=7)
        assert agg["llm_calls"]["count"] == 2
        assert agg["llm_calls"]["prompt_tokens"] == 10200
        assert agg["llm_calls"]["completion_tokens"] == 740
        assert agg["queries"]["count"] == 2
        assert agg["gate_fires"] == {"out_of_scope": 1}
        assert len(agg["per_model"]) == 2
        assert {k["kind"] for k in agg["per_kind"]} == {"router", "answer"}
        assert agg["recent_queries"][0]["gates_fired"] == "out_of_scope"
        assert agg["per_user"][0]["user"] == "leonard"

    def test_user_tagging(self):
        telemetry.set_current_user("guest")
        telemetry.record_query("test", exit_reason="done")
        telemetry.set_current_user("leonard")
        telemetry.record_query("test2", exit_reason="done")
        agg = telemetry.aggregates(days=1)
        users = {u["user"]: u["queries"] for u in agg["per_user"]}
        assert users == {"guest": 1, "leonard": 1}

    def test_fail_silent_on_bad_path(self, monkeypatch):
        monkeypatch.setenv("ORIKTA_TELEMETRY_DB", "/nonexistent/dir/x.db")
        # must not raise
        telemetry.record_llm_call("router", "m", 1, 1, 1.0)
        telemetry.record_query("q")
        assert telemetry.aggregates(7).get("error")

    def test_days_clamped(self):
        agg = telemetry.aggregates(days=5000)
        assert agg["days"] == 90
        agg = telemetry.aggregates(days=0)   # 0 = unset → default 7
        assert agg["days"] == 7


class TestUsageExtraction:
    def test_usage_of_object(self):
        from utils.llm_client import _usage_of

        class U:
            prompt_tokens = 10
            completion_tokens = 20

        class R:
            usage = U()

        assert _usage_of(R()) == (10, 20)
        assert _usage_of(U()) == (10, 20)

    def test_usage_of_none_and_garbage(self):
        from utils.llm_client import _usage_of
        assert _usage_of(None) == (None, None)
        assert _usage_of(object()) == (None, None)

    def test_usage_of_dict(self):
        from utils.llm_client import _usage_of
        assert _usage_of({"prompt_tokens": 5, "completion_tokens": 6}) == (5, 6)


class TestAdminEndpoint:
    @pytest.fixture
    def client(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "guest")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
        monkeypatch.setattr(server, "SESSION_SECRET", "test-secret")
        return TestClient(server.app)

    def test_owner_gets_aggregates(self, client):
        telemetry.record_query("Analyze Bellingham")
        r = client.post("/api/login",
                        json={"user": "leonard", "password": "owner-pass"})
        assert r.status_code == 200
        resp = client.get("/api/admin/telemetry?days=7")
        assert resp.status_code == 200
        body = resp.json()
        assert body["queries"]["count"] >= 1

    def test_guest_gets_403(self, client):
        r = client.post("/api/login",
                        json={"user": "guest", "password": "guest-pass"})
        assert r.status_code == 200
        resp = client.get("/api/admin/telemetry")
        assert resp.status_code == 403

    def test_unauthenticated_gets_401(self, client):
        assert client.get("/api/admin/telemetry").status_code == 401
