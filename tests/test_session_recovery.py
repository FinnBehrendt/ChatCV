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


def test_idle_reset_commits_before_reporting_expiry(site, monkeypatch):
    import sqlite3
    from contextlib import closing

    from app.modules.messages import Turn

    launch, path = site
    now = 100.0
    monkeypatch.setattr(conversations, "time", lambda: now)
    client = launch()
    login(client)
    assert client.post("/chat/conversation").status_code == 204
    store = client.app.state.conversations
    visitor = client.cookies["visitor_session"]
    chat = store.resolve(visitor, store.identifiers(visitor)[0])
    with chat.reserve_generation("one").running() as revision:
        chat.append_turn(
            "Example",
            Turn(
                type="summary",
                request_id="sample",
                client_message_id="one",
                question="Example",
                text="Result",
                sources=[],
            ),
            revision=revision,
        )
    now += store.idle
    with pytest.raises(conversations.ConversationExpired):
        chat.prepare()
    with closing(sqlite3.connect(path)) as reader:
        assert reader.execute("SELECT count(*) FROM chats").fetchone()[0] == 0
        assert reader.execute("SELECT count(*) FROM turns").fetchone()[0] == 0
        assert reader.execute("SELECT count(*) FROM receipts").fetchone()[0] == 0
    assert not store.db.in_transaction
    rejected = client.post("/chat/conversation")
    assert rejected.status_code == 409
    assert rejected.headers["X-Conversation-Status"] == "expired"
    assert client.post("/chat/conversation").status_code == 204


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("mode", ["questions", "full"])
def test_upgrade_keeps_old_chats_private(tmp_path, monkeypatch, version, mode):
    import sqlite3
    from contextlib import closing

    from app.modules.messages import Turn

    path = tmp_path / "synthetic.db"
    backup = tmp_path / "backup.db"

    def connect() -> conversations.ConversationStore:
        return conversations.ConversationStore(
            database=str(path), max_turns=3, idle_seconds=60, capacity=4
        )

    def complete(chat):
        with chat.reserve_generation("one").running() as revision:
            chat.append_turn(
                "Example",
                Turn(
                    type="answer",
                    request_id="sample",
                    client_message_id="one",
                    question="Example",
                    text="Result",
                    sources=[],
                ),
                revision=revision,
            )

    monkeypatch.setattr(conversations.config, "review_mode", "stats")
    with closing(connect()) as store:
        visitor, first = store.create(None)
        complete(store.resolve(visitor, first))
        _, second = store.create(visitor)
    with closing(sqlite3.connect(path)) as db, closing(sqlite3.connect(backup)) as copy:
        db.executescript("DROP TABLE shared_questions; DROP TABLE review;")
        if version == 1:
            db.execute("ALTER TABLE chats DROP COLUMN legacy")
        db.execute(f"PRAGMA user_version={version}")
        db.backup(copy)

    monkeypatch.setattr(conversations.config, "review_mode", mode)
    with closing(connect()) as upgraded:
        assert upgraded.db.execute("PRAGMA user_version").fetchone()[0] == 3
        old = upgraded.resolve(visitor, first)
        assert old.transcript()[0].text == "Result"
        empty = upgraded.resolve(visitor, second)
        assert empty.transcript() == []
        for chat in (old, empty):
            assert chat.review_status().mode == "stats"
            with pytest.raises(ValueError):
                chat.share(True, "one" if mode == "questions" else None)
        complete(empty)
        with pytest.raises(ValueError):
            empty.share(True, "one" if mode == "questions" else None)
        assert upgraded.open(visitor)[1].id == first
        assert upgraded.clear(visitor, current_only=True)
        other, replacement = upgraded.identifiers(visitor)
        assert other == second
        assert replacement != first
    with closing(connect()) as fresh:
        assert fresh.open(visitor)[1].id == replacement
        assert fresh.identifiers(visitor) == [second, replacement]
        new = fresh.resolve(*fresh.create(visitor))
        if mode == "full":
            new.share(True)
            complete(new)
            assert new.review_status().full
        else:
            complete(new)
            new.share(True, "one")
            assert new.review_status().questions == ["one"]

    with closing(sqlite3.connect(backup)) as copy, closing(sqlite3.connect(path)) as db:
        copy.backup(db)
        assert db.execute("PRAGMA user_version").fetchone()[0] == version
        assert db.execute("SELECT id FROM chats ORDER BY rowid").fetchall() == [
            (first,),
            (second,),
        ]
        assert db.execute("SELECT chat FROM turns").fetchall() == [(first,)]
        assert not db.execute(
            "SELECT name FROM sqlite_master WHERE name IN ('review', 'shared_questions')"
        ).fetchall()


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
