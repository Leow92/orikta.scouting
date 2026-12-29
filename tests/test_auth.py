"""
Tests for the cookie auth — owner + optional guest account.

Fully offline: credentials are monkeypatched onto the server module, the
login endpoint is exercised through the FastAPI TestClient.
"""
from __future__ import annotations
import pytest
from fastapi.testclient import TestClient

import server


@pytest.fixture
def client(monkeypatch):
    """Auth enabled, owner + guest configured."""
    monkeypatch.setattr(server, "QA_USER", "leonard")
    monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
    monkeypatch.setattr(server, "GUEST_USER", "guest")
    monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
    monkeypatch.setattr(server, "SESSION_SECRET", "test-secret")
    return TestClient(server.app)


class TestCheckCredentials:
    def test_owner_pair(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "guest")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
        assert server._check_credentials("leonard", "owner-pass") == "leonard"

    def test_guest_pair(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "guest")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
        assert server._check_credentials("guest", "guest-pass") == "guest"

    def test_wrong_password(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "guest")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
        assert server._check_credentials("leonard", "guest-pass") is None
        assert server._check_credentials("guest", "owner-pass") is None

    def test_guest_disabled_when_unset(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "")
        assert server._check_credentials("guest", "") is None
        assert server._check_credentials("leonard", "owner-pass") == "leonard"

    def test_empty_inputs(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "guest")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
        assert server._check_credentials("", "owner-pass") is None
        assert server._check_credentials("leonard", "") is None


class TestLoginEndpoint:
    def test_owner_login_identity(self, client):
        r = client.post("/api/login",
                        json={"user": "leonard", "password": "owner-pass"})
        assert r.status_code == 200
        assert r.json()["user"] == "leonard"
        check = client.get("/api/auth/check")
        assert check.status_code == 200
        assert check.json()["user"] == "leonard"

    def test_guest_login_identity(self, client):
        r = client.post("/api/login",
                        json={"user": "guest", "password": "guest-pass"})
        assert r.status_code == 200
        assert r.json()["user"] == "guest"
        check = client.get("/api/auth/check")
        assert check.status_code == 200
        assert check.json()["user"] == "guest"

    def test_invalid_credentials_401(self, client):
        r = client.post("/api/login",
                        json={"user": "guest", "password": "wrong"})
        assert r.status_code == 401
        assert client.get("/api/auth/check").status_code == 401

    def test_cross_pair_rejected(self, client):
        # guest username with owner password must not log in
        r = client.post("/api/login",
                        json={"user": "guest", "password": "owner-pass"})
        assert r.status_code == 401
