"""Synthetic cookies only, no provider or candidate data."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import routes
from app.auth import auth
from app.modules import conversations


@pytest.fixture
def site(monkeypatch, tmp_path):
    path = tmp_path / "sessions.db"
    monkeypatch.setattr(conversations.config, "conversation_db", str(path))
    monkeypatch.setattr(
        auth,
        "INVITE_CODES",
        {"synthetic-invite": {"active": True, "company": "Example"}},
    )
    monkeypatch.setattr(routes.config.candidate.profile, "actions", ["chat"])

    def launch():
        app = FastAPI()
        app.include_router(routes.router)
        return TestClient(app, base_url="http://localhost")

    return launch, path


def login(client):
    assert (
        client.post("/auth/login", json={"invite_code": "synthetic-invite"}).status_code
        == 200
    )


def test_session_restores_without_bearer_or_invite_and_logout_blocks_replay(site):
    launch, path = site
    client = launch()
    login(client)
    identifier = client.post("/api/v1/conversations").json()["id"]
    replay = launch()
    replay.cookies.update(client.cookies)
    for secret in [*client.cookies.values(), "synthetic-invite"]:
        assert secret.encode() not in path.read_bytes()

    url = f"/api/v1/conversations/{identifier}"
    assert replay.get(url).status_code == 200
    assert replay.post("/auth/logout").status_code == 200
    assert launch().get(url, cookies=client.cookies).status_code == 401


def test_shared_invite_cannot_use_another_sessions_visitor_cookie(site):
    launch, _ = site
    first, second = launch(), launch()
    for client in (first, second):
        login(client)
        assert client.post("/api/v1/conversations").status_code == 201
    url = "/api/v1/conversations/" + first.get("/api/v1/conversations").json()[0]["id"]
    second.cookies.clear()
    login(second)
    second.cookies["visitor_session"] = first.cookies["visitor_session"]
    assert second.get(url).status_code in (404, 409)
    assert second.delete(url).status_code in (404, 409)
    assert first.get(url).status_code == 200


def test_expired_session_cannot_commit_pending_turn(site, monkeypatch):
    from app.modules.messages import Turn

    launch, _ = site
    clock = [100.0]
    monkeypatch.setattr(conversations, "time", lambda: clock[0])
    monkeypatch.setattr(routes.config.security, "session_timeout_hours", 1)
    monkeypatch.setattr(routes.config, "conversation_idle_minutes", 120)
    client = launch()
    login(client)
    identifier = client.post("/api/v1/conversations").json()["id"]
    chat = client.app.state.conversations.resolve(
        client.cookies["visitor_session"], identifier
    )
    with chat.reserve_generation().running() as revision:
        clock[0] += 3600
        assert client.get("/api/v1/conversations").status_code == 401
        with pytest.raises(conversations.ConversationExpired):
            chat.append_turn(
                "Example",
                Turn(
                    type="summary",
                    request_id="sample",
                    question="Example",
                    text="Result",
                    sources=[],
                ),
                revision=revision,
            )


def test_startup_rejects_newer_schema_without_overwriting(site, monkeypatch):
    import sqlite3

    import main

    _, path = site
    monkeypatch.setattr(main.app.state, "conversations", None, raising=False)
    monkeypatch.setattr(main.config, "monitoring_destination", "off")
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version=99")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Unsupported conversation schema"), TestClient(
        main.app
    ):
        pass
    assert path.read_bytes() == original


def test_database_cannot_be_placed_in_public_tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    public = tmp_path / "static"
    public.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(public, target_is_directory=True)
    with pytest.raises(ValueError, match="public"):
        conversations.ConversationStore(
            database=str(alias / "private.sqlite3"),
            max_turns=3,
            idle_seconds=60,
            capacity=2,
        )
    assert not list(public.iterdir())


def test_memory_default_creates_no_files_and_forgets_visitor_on_restart(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    options = {"max_turns": 1, "idle_seconds": 300, "capacity": 2}
    store = conversations.ConversationStore(**options)
    token, identifier = store.create(None)
    assert store.identifiers(token) == [identifier]
    store.close()
    fresh = conversations.ConversationStore(**options)
    with pytest.raises(conversations.ConversationExpired):
        fresh.resolve(token, identifier)
    fresh.close()
    assert not list(tmp_path.iterdir())


def test_revoked_session_cannot_create_chat_after_admission():
    store = conversations.ConversationStore(max_turns=3, idle_seconds=30, capacity=3)
    store.authenticate("synthetic-login", "example", 60)
    store.revoke("synthetic-login")
    with pytest.raises(conversations.ConversationExpired):
        store.create(None, "synthetic-login")
