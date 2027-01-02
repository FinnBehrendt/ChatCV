"""Synthetic conflicts between visitors' tabs and the local report."""

import json
import sqlite3
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import review
from app.api import routes
from app.auth import auth
from app.config import config
from app.modules.conversations import ConversationStore
from app.modules.messages import Turn


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "conversation_db", str(tmp_path / "synthetic.db"))
    monkeypatch.setattr(config, "invite_codes", {})
    monkeypatch.setattr(auth, "INVITE_CODES", {})
    monkeypatch.setattr(config.candidate.profile, "actions", ["chat", "summary"])
    monkeypatch.setattr(config, "review_mode", "full")
    db = ConversationStore(
        max_turns=3, idle_seconds=1800, capacity=10, database=config.conversation_db
    )
    yield db
    db.close()


@pytest.fixture
def visitor(store):
    app = FastAPI()
    app.state.conversations = store
    app.include_router(routes.router)
    with TestClient(app) as client:
        identifier = client.post("/api/v1/conversations").json()["id"]
        yield client, identifier


def complete(chat):
    with chat.reserve_generation("one").running() as revision:
        chat.append_turn(
            "Synthetic query",
            Turn(
                type="answer",
                request_id="synthetic",
                client_message_id="one",
                question="Synthetic question",
                text="Synthetic answer",
                sources=[],
            ),
            revision=revision,
        )


@pytest.mark.parametrize(
    "body",
    [
        {"action": "question", "text": "Example?"},
        {"action": "summary", "style": "bullet"},
    ],
)
@pytest.mark.parametrize(
    "expected", [{}, {"expected_full": False}, {"expected_full": True}]
)
@pytest.mark.parametrize("streaming", [False, True])
def test_changed_review_blocks_generation(
    visitor, monkeypatch, body, expected, streaming
):
    client, identifier = visitor
    path = f"/api/v1/conversations/{identifier}"
    provider = Mock()
    monkeypatch.setattr(routes, "get_chat_completion", provider)
    monkeypatch.setattr(routes, "get_auto_summary", provider)
    assert client.put(path + "/review", json={"enabled": True}).status_code == 204
    if expected.get("expected_full"):
        assert client.put(path + "/review", json={"enabled": False}).status_code == 204
    response = client.post(
        "/api/v1/messages",
        headers={"Accept": "application/x-ndjson"} if streaming else {},
        json={
            "conversation_id": identifier,
            "client_message_id": "one",
            **body,
            **expected,
        },
    )
    if streaming:
        frames = [json.loads(line) for line in response.iter_lines()]
        assert [frame["event"] for frame in frames] == ["start", "progress", "error"]
        assert frames[-1]["code"] == "review_changed"
    else:
        assert response.status_code == 409
        assert response.headers["X-Conversation-Status"] == "review_changed"
    provider.assert_not_called()
    assert client.get(path).json()["turns"] == []


@pytest.mark.parametrize("mode", ["questions", "full"])
def test_wrong_scope_cannot_revoke(visitor, store, monkeypatch, mode):
    client, identifier = visitor
    monkeypatch.setattr(config, "review_mode", mode)
    if mode == "questions":
        identifier = client.post("/api/v1/conversations").json()["id"]
    chat = store.resolve(client.cookies["visitor_session"], identifier)
    path = f"/api/v1/conversations/{identifier}/review"
    full = {"enabled": False}
    question = {"enabled": False, "client_message_id": "one"}
    if mode == "full":
        chat.share(True)
    complete(chat)
    if mode == "questions":
        chat.share(True, "one")
    valid, invalid = (full, question) if mode == "full" else (question, full)
    assert client.put(path, json=invalid).status_code == 409
    assert review.report()["items"]
    for _ in range(2):
        assert client.put(path, json=valid).status_code == 204
    assert review.report()["items"] == []


def test_expiry_during_snapshot_setup(store, monkeypatch):
    chat = store.resolve(*store.create(None))
    chat.share(True)
    complete(chat)
    connect = sqlite3.connect
    clock = store.now()

    def delayed_connection(database, **options):
        assert options["uri"] is True
        db = connect(database, **options)

        def advance(sql):
            nonlocal clock
            if sql == "PRAGMA user_version":
                clock += config.conversation_idle_minutes * 60 + 1

        db.set_trace_callback(advance)
        return db

    monkeypatch.setattr(review, "time", lambda: clock)
    monkeypatch.setattr(sqlite3, "connect", delayed_connection)
    assert review.report() == {"turns": 0, "chats": 0, "items": []}


@pytest.mark.parametrize("method", ["get", "put"])
def test_delete_after_resolution_during_generation(visitor, store, monkeypatch, method):
    client, identifier = visitor
    owner = client.cookies["visitor_session"]
    resolve = store.resolve
    chat = resolve(owner, identifier)

    def resolve_then_delete(visitor_id, chat_id):
        resolved = resolve(visitor_id, chat_id)
        monkeypatch.setattr(store, "resolve", resolve)
        store.delete(owner, identifier)
        return resolved

    with chat.reserve_generation("pending").running():
        monkeypatch.setattr(store, "resolve", resolve_then_delete)
        path = f"/api/v1/conversations/{identifier}"
        response = (
            client.get(path)
            if method == "get"
            else client.put(path + "/review", json={"enabled": False})
        )
        assert response.status_code == 404
    assert review.report()["chats"] == 0
