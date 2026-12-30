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
