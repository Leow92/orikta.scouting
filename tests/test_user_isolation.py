"""
Tests for user isolation — chat history and shortlists are scoped by the
session user. A guest must never list, read, or delete the owner's data.
"""
from __future__ import annotations
import os

import pytest
from fastapi.testclient import TestClient

import server
import utils.chat_store as chat_store
import utils.telemetry as telemetry
from tools.shortlist import get_shortlist, shortlist


@pytest.fixture(autouse=True)
def _tmp_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("ORIKTA_CHAT_DB", str(tmp_path / "chat.db"))
    monkeypatch.setenv("ORIKTA_SHORTLIST_DB", str(tmp_path / "shortlists.db"))
    yield


class TestChatStoreIsolation:
    def test_list_only_own(self):
        a = chat_store.create_conversation("owner thread", user="leonard")
        b = chat_store.create_conversation("guest thread", user="guest")
        assert [c["id"] for c in chat_store.list_conversations("leonard")] == [a]
        assert [c["id"] for c in chat_store.list_conversations("guest")] == [b]

    def test_get_blocked_across_users(self):
        a = chat_store.create_conversation("owner thread", user="leonard")
        assert chat_store.get_conversation(a, user="leonard") is not None
        assert chat_store.get_conversation(a, user="guest") is None

    def test_delete_blocked_across_users(self):
        a = chat_store.create_conversation("owner thread", user="leonard")
        assert chat_store.delete_conversation(a, user="guest") is False
        assert chat_store.delete_conversation(a, user="leonard") is True

    def test_assign_orphans(self):
        legacy = chat_store.create_conversation("pre-isolation", user="")
        assert chat_store.assign_orphans("leonard") == 1
        assert chat_store.get_conversation(legacy, user="leonard") is not None
        assert chat_store.get_conversation(legacy, user="guest") is None
        assert chat_store.assign_orphans("leonard") == 0   # idempotent


class TestShortlistIsolation:
    def test_same_list_name_per_user(self):
        shortlist("add", players=["Bellingham"], user="leonard")
        shortlist("add", players=["Saliba"], user="guest")
        assert get_shortlist("default", user="leonard") == ["Bellingham"]
        assert get_shortlist("default", user="guest") == ["Saliba"]

    def test_clear_only_own(self):
        shortlist("add", players=["Bellingham"], user="leonard")
        shortlist("add", players=["Saliba"], user="guest")
        shortlist("clear", user="guest")
        assert get_shortlist("default", user="guest") == []
        assert get_shortlist("default", user="leonard") == ["Bellingham"]

    def test_contextvar_user(self):
        telemetry.set_current_user("guest")
        shortlist("add", players=["Yamal"])
        assert get_shortlist("default", user="guest") == ["Yamal"]
        assert get_shortlist("default", user="leonard") == []
        telemetry.set_current_user("unknown")   # restore

    def test_assign_orphans(self):
        shortlist("add", players=["Mbappé"], user="")
        from tools.shortlist import assign_orphans
        assert assign_orphans("leonard") == 1
        assert get_shortlist("default", user="leonard") == ["Mbappé"]
        assert get_shortlist("default", user="guest") == []


class TestConversationEndpoints:
    @pytest.fixture
    def client(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "guest")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
        monkeypatch.setattr(server, "SESSION_SECRET", "test-secret")
        return TestClient(server.app)

    @staticmethod
    def _login(client, user, pw):
        r = client.post("/api/login", json={"user": user, "password": pw})
        assert r.status_code == 200

    def test_guest_cannot_see_owner_conversations(self, client):
        owner_id = chat_store.create_conversation("owner secret", user="leonard")
        chat_store.add_message(owner_id, "user", "Analyze Bellingham")
        guest_id = chat_store.create_conversation("guest thread", user="guest")

        self._login(client, "guest", "guest-pass")
        listed = client.get("/api/conversations").json()["conversations"]
        assert [c["id"] for c in listed] == [guest_id]
        assert client.get(f"/api/conversations/{owner_id}").status_code == 404
        assert client.delete(f"/api/conversations/{owner_id}").status_code == 404
        # owner still sees theirs
        self._login(client, "leonard", "owner-pass")
        listed = client.get("/api/conversations").json()["conversations"]
        assert owner_id in [c["id"] for c in listed]
        assert client.get(f"/api/conversations/{owner_id}").status_code == 200


class TestChatOwnership:
    """Second external review, item 2: conversation_id must be checked
    against the session user BEFORE writing — a foreign conversation_id
    gets 404, never a cross-user write. Failing-test-first: these were
    written BEFORE the fix and failed (foreign ids were accepted and
    written into the owner's history)."""

    @pytest.fixture()
    def client(self, monkeypatch):
        monkeypatch.setattr(server, "QA_USER", "leonard")
        monkeypatch.setattr(server, "QA_PASSWORD", "owner-pass")
        monkeypatch.setattr(server, "GUEST_USER", "guest")
        monkeypatch.setattr(server, "GUEST_PASSWORD", "guest-pass")
        monkeypatch.setattr(server, "SESSION_SECRET", "test-secret")
        return TestClient(server.app)

    @staticmethod
    def _login(client, user, pw):
        r = client.post("/api/login", json={"user": user, "password": pw})
        assert r.status_code == 200

    def test_foreign_conversation_id_gets_404(self, client):
        owner_id = chat_store.create_conversation("owner secret", user="leonard")
        self._login(client, "guest", "guest-pass")
        # filler message: exercises the write path without pipeline calls
        r = client.post("/api/chat", json={
            "message": "ok merci", "conversation_id": owner_id})
        assert r.status_code == 404, (
            f"foreign conversation_id must 404, got {r.status_code}")

    def test_no_cross_user_write(self, client):
        owner_id = chat_store.create_conversation("owner secret", user="leonard")
        self._login(client, "guest", "guest-pass")
        client.post("/api/chat", json={
            "message": "ok merci", "conversation_id": owner_id})
        conv = chat_store.get_conversation(owner_id, user="leonard")
        messages = conv["messages"] if conv else []
        assert messages == [], (
            f"guest wrote into the owner's conversation: {messages}")

    def test_own_conversation_id_accepted(self, client):
        owner_id = chat_store.create_conversation("owner thread", user="leonard")
        self._login(client, "leonard", "owner-pass")
        r = client.post("/api/chat", json={
            "message": "ok merci", "conversation_id": owner_id})
        assert r.status_code == 200

    def test_owns_conversation_store_check(self):
        owner_id = chat_store.create_conversation("owner thread", user="leonard")
        assert chat_store.owns_conversation(owner_id, "leonard") is True
        assert chat_store.owns_conversation(owner_id, "guest") is False
        assert chat_store.owns_conversation(999999, "leonard") is False
