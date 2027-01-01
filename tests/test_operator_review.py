"""Private reports over synthetic visitor data."""

import pytest

from app.config import config
from app.modules.conversations import ConversationStore
from app.modules.messages import Turn


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "review_mode", "stats")
    monkeypatch.setattr(config, "conversation_db", str(tmp_path / "chat.db"))
    monkeypatch.setattr(config, "invite_codes", {})
    monkeypatch.setattr(config.candidate.profile, "actions", ["chat"])
    with_store = ConversationStore(
        max_turns=2, idle_seconds=1800, capacity=10, database=config.conversation_db
    )
    yield with_store
    with_store.close()


def test_default_review_mode(monkeypatch):
    from app.config import AppConfig

    monkeypatch.delenv("REVIEW_MODE", raising=False)
    assert AppConfig(_env_file=None).review_mode == "stats"


def complete(chat, key="one", project="sky"):
    with chat.reserve_generation(key).running() as revision:
        chat.append_turn(
            "internal context",
            Turn(
                type="answer",
                request_id="private",
                client_message_id=key,
                question="Synthetic question",
                project_id=project,
                text="Synthetic answer",
                sources=[],
            ),
            revision=revision,
        )


def test_default_counts_only_live_turns(store):
    from app.review import report

    chat = store.resolve(*store.create(None))
    complete(chat)
    assert report() == {"turns": 1, "chats": 1, "items": []}
    assert report(project="other")["turns"] == 0
    assert report(project="sky")["turns"] == 1


def test_only_owner_can_share_one_completed_question(store, monkeypatch):
    from app.modules import conversations
    from app.review import report

    monkeypatch.setattr(config, "review_mode", "questions")
    owner, identifier = store.create(None)
    chat = store.resolve(owner, identifier)
    complete(chat)
    complete(chat, "two")
    assert report()["items"] == []
    with pytest.raises(conversations.ConversationExpired):
        store.resolve("other", identifier).share(True, "one")
    chat.share(True, "one")
    assert chat.review_status().questions == ["one"]
    assert report()["items"] == [{"question": "Synthetic question"}]
    monkeypatch.setattr(conversations.config, "review_mode", "full")
    assert report()["items"] == []
    chat.share(False, "one")
    monkeypatch.setattr(config, "review_mode", "questions")
    assert report()["items"] == []


def test_full_requires_prior_grant_and_expires_before_cleanup(store, monkeypatch):
    from app.review import report

    old = store.resolve(*store.create(None))
    monkeypatch.setattr(config, "review_mode", "full")
    with pytest.raises(ValueError):
        old.share(True)
    chat = store.resolve(*store.create(None))
    chat.share(True)
    complete(chat)
    assert report()["items"] == [
        {"chat": 1, "question": "Synthetic question", "answer": "Synthetic answer"}
    ]
    with pytest.raises(ValueError):
        chat.share(True)
    chat.share(False)
    assert report()["items"] == []
    second = store.resolve(*store.create(None))
    second.share(True)
    complete(second)
    monkeypatch.setattr(
        "app.review.time", lambda: store.now() + config.conversation_idle_minutes * 60
    )
    assert report()["turns"] == 0


def test_visitor_controls_are_bound_to_the_owned_chat(store, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.routes import router
    from app.auth import auth

    monkeypatch.setattr(auth, "INVITE_CODES", {})
    monkeypatch.setattr(config, "review_mode", "full")
    app = FastAPI()
    app.state.conversations = store
    app.include_router(router)
    client = TestClient(app)
    path = "/api/v1/conversations/" + client.post("/api/v1/conversations").json()["id"]
    assert client.get(path).json()["review"]["mode"] == "full"
    assert (
        TestClient(app).put(path + "/review", json={"enabled": True}).status_code == 404
    )
    assert client.put(path + "/review", json={"enabled": True}).status_code == 204
    assert client.get(path).json()["review"]["full"]
    assert client.put(path + "/review", json={"enabled": False}).status_code == 204
    assert not client.get(path).json()["review"]["full"]


def test_local_command_filters_by_utc_day(store, capsys, monkeypatch):
    import json
    from datetime import UTC, datetime

    from app.review import main

    midnight = datetime(2026, 12, 2, tzinfo=UTC).timestamp()
    now = midnight - 1
    monkeypatch.setattr("app.modules.conversations.time", lambda: now)
    monkeypatch.setattr("app.review.time", lambda: now)
    chat = store.resolve(*store.create(None))
    complete(chat)
    now = midnight
    complete(chat, "two")
    complete(store.resolve(*store.create(None)), "three", project="sea")

    def count(day, project=None):
        args = ["--date", day]
        if project:
            args.extend(["--project", project])
        main(args)
        return json.loads(capsys.readouterr().out)["turns"]

    assert count("2026-12-01", "sky") == 1
    assert count("2026-12-01", "sea") == 0
    assert count("2026-12-02") == 2
    assert count("2026-12-02", "sky") == 1
    assert count("2026-12-02", "sea") == 1
    assert count("2026-12-03") == 0


def test_restart_in_stats_cancels_grants_even_after_switching_back(store, monkeypatch):
    from app.review import report

    monkeypatch.setattr(config, "review_mode", "full")
    chat = store.resolve(*store.create(None))
    chat.share(True)
    complete(chat)
    monkeypatch.setattr(config, "review_mode", "stats")
    restarted = ConversationStore(
        max_turns=2, idle_seconds=1800, capacity=10, database=config.conversation_db
    )
    restarted.close()
    monkeypatch.setattr(config, "review_mode", "full")
    assert report()["items"] == []


def test_trim_delete_and_session_revocation_remove_visibility(store, monkeypatch):
    from app.review import report

    monkeypatch.setattr(config, "review_mode", "questions")
    monkeypatch.setattr(config, "invite_codes", {"synthetic": {"active": True}})
    store.authenticate("session", "synthetic", 120)
    owner, identifier = store.create(None, "session")
    chat = store.resolve(owner, identifier)
    complete(chat)
    chat.share(True, "one")
    assert report()["items"] == [{"question": "Synthetic question"}]
    config.invite_codes["synthetic"]["active"] = False
    assert report()["turns"] == 0
    config.invite_codes["synthetic"]["active"] = True
    complete(chat, "two")
    complete(chat, "three")
    assert report() == {"chats": 1, "turns": 2, "items": []}
    chat.share(True, "two")
    store.delete(owner, identifier)
    assert report()["turns"] == 0
    other = store.resolve(*store.create(None, "session"))
    complete(other)
    other.share(True, "one")
    store.revoke("session")
    assert report()["turns"] == 0


def test_unavailable_database_is_never_created(tmp_path, monkeypatch, capsys):
    from app.review import main

    path = tmp_path / "missing.db"
    monkeypatch.setattr(config, "conversation_db", str(path))
    monkeypatch.setattr(config.candidate.profile, "actions", ["chat"])
    with pytest.raises(SystemExit) as error:
        main([])
    assert error.value.code == 1
    assert not path.exists()
    assert capsys.readouterr().out == ""
