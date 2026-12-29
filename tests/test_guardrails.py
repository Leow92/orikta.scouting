"""
Tests for the deterministic guardrails + anonymous trial + access requests.

Fully offline: in-memory state is reset per test, stores go to tmp paths,
the pipeline is never invoked (chat tests stub the worker's dependencies
where needed and only exercise the guardrail layer).
"""
from __future__ import annotations
import pytest
from fastapi.testclient import TestClient

import server
import utils.guardrails as guardrails


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("ORIKTA_ACCESS_DB", str(tmp_path / "access.db"))
    guardrails.reset_for_tests()
    yield
    guardrails.reset_for_tests()


class TestLengthCap:
    def test_under_cap_ok(self):
        ok, n = guardrails.check_length("x" * 2000)
        assert ok and n == 2000

    def test_over_cap_rejected(self):
        ok, n = guardrails.check_length("x" * 2001)
        assert not ok and n == 2001

    def test_empty(self):
        ok, n = guardrails.check_length("")
        assert ok and n == 0


class TestBurstLimiter:
    def test_allows_up_to_limit(self):
        assert all(guardrails.allow_burst("k") for _ in range(10))
        assert not guardrails.allow_burst("k")          # 11th blocked

    def test_keys_are_independent(self):
        for _ in range(10):
            guardrails.allow_burst("a")
        assert guardrails.allow_burst("b")

    def test_custom_limit(self):
        assert guardrails.allow_burst("c", limit=2)
        assert guardrails.allow_burst("c", limit=2)
        assert not guardrails.allow_burst("c", limit=2)


class TestAnonTrial:
    def test_five_per_day_then_exhausted(self):
        ip = "1.2.3.4"
        assert guardrails.anon_remaining(ip) == 5
        for _ in range(5):
            assert guardrails.consume_anon(ip)
        assert not guardrails.consume_anon(ip)
        assert guardrails.anon_remaining(ip) == 0

    def test_ips_are_independent(self):
        for _ in range(5):
            guardrails.consume_anon("5.5.5.5")
        assert guardrails.consume_anon("6.6.6.6")


class TestAccessRequests:
    def test_validation(self):
        assert guardrails.valid_access_request("Leonard", "a@b.co", "") is None
        assert guardrails.valid_access_request("", "a@b.co", "") is not None
        assert guardrails.valid_access_request("X", "not-an-email", "") is not None
        assert guardrails.valid_access_request("X", "a@b.co", "y" * 501) is not None

    def test_record_list_delete(self):
        rid = guardrails.record_access_request("Leonard", "a@b.co", "hi", "1.1.1.1")
        assert rid is not None
        reqs = guardrails.list_access_requests()
        assert len(reqs) == 1 and reqs[0]["email"] == "a@b.co"
        assert guardrails.delete_access_request(rid)
        assert guardrails.list_access_requests() == []


class TestChatGuardrails:
    @pytest.fixture
    def client(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "guest")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
        monkeypatch.setattr(server, "SESSION_SECRET", "test-secret")
        return TestClient(server.app)

    def test_length_cap_413(self, client):
        r = client.post("/api/chat", json={"message": "x" * 3000})
        assert r.status_code == 413
        assert "too long" in r.json()["detail"]

    def test_anonymous_trial_exhausts(self, client):
        # no login → 5 anonymous queries allowed, 6th is 429.
        # The pipeline runs for the first 5 — stub route_query to keep it
        # offline and fast.
        from unittest.mock import patch
        with patch("server.route_query",
                   return_value=("stub answer", "English")):
            for i in range(5):
                r = client.post("/api/chat", json={"message": f"q{i}"})
                assert r.status_code == 200, f"query {i+1} should pass"
            r = client.post("/api/chat", json={"message": "sixth"})
            assert r.status_code == 429
            assert "Trial exhausted" in r.json()["detail"]

    def test_authenticated_not_limited_by_trial(self, client):
        from unittest.mock import patch
        client.post("/api/login",
                    json={"user": "leonard", "password": "owner-pass"})
        with patch("server.route_query",
                   return_value=("stub answer", "English")):
            for i in range(8):   # beyond the anon quota, still fine
                r = client.post("/api/chat", json={"message": f"q{i}"})
                assert r.status_code == 200

    def test_burst_limit_429(self, client):
        from unittest.mock import patch
        client.post("/api/login",
                    json={"user": "leonard", "password": "owner-pass"})
        with patch("server.route_query",
                   return_value=("stub answer", "English")):
            for i in range(10):
                r = client.post("/api/chat", json={"message": f"q{i}"})
                assert r.status_code == 200
            r = client.post("/api/chat", json={"message": "one too many"})
            assert r.status_code == 429

    def test_anonymous_chat_creates_no_conversation(self, client):
        from unittest.mock import patch
        import utils.chat_store as chat_store
        with patch("server.route_query",
                   return_value=("stub answer", "English")):
            r = client.post("/api/chat", json={"message": "Analyze Bellingham"})
            assert r.status_code == 200
        # no conversation was stored for the anonymous user
        assert chat_store.list_conversations("anon") == []


class TestAccessRequestEndpoints:
    @pytest.fixture
    def client(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "guest")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
        monkeypatch.setattr(server, "SESSION_SECRET", "test-secret")
        return TestClient(server.app)

    def test_submit_and_owner_queue(self, client):
        r = client.post("/api/access-request",
                        json={"name": "Leonard", "email": "a@b.co",
                              "message": "let me in"})
        assert r.status_code == 200 and r.json()["ok"]

        # guest cannot see the queue
        client.post("/api/login", json={"user": "guest", "password": "guest-pass"})
        assert client.get("/api/admin/access-requests").status_code == 403

        # owner can, and can delete
        client.post("/api/login",
                    json={"user": "leonard", "password": "owner-pass"})
        r = client.get("/api/admin/access-requests")
        assert r.status_code == 200
        reqs = r.json()["requests"]
        assert len(reqs) == 1 and reqs[0]["email"] == "a@b.co"
        rid = reqs[0]["id"]
        assert client.delete(f"/api/admin/access-requests/{rid}").status_code == 200
        assert client.get("/api/admin/access-requests").json()["requests"] == []

    def test_invalid_email_422(self, client):
        r = client.post("/api/access-request",
                        json={"name": "X", "email": "nope", "message": ""})
        assert r.status_code == 422

    def test_access_request_spam_429(self, client):
        for _ in range(5):
            r = client.post("/api/access-request",
                            json={"name": "X", "email": "a@b.co", "message": ""})
            assert r.status_code == 200
        r = client.post("/api/access-request",
                        json={"name": "X", "email": "a@b.co", "message": ""})
        assert r.status_code == 429
