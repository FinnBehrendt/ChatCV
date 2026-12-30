import logging

import pytest
from fastapi import FastAPI, Request
from pytest import LogCaptureFixture, MonkeyPatch

from app.auth import auth
from app.modules.conversations import ConversationStore


@pytest.fixture
def store():
    return ConversationStore(max_turns=3, idle_seconds=60, capacity=2)


def test_generated_session_token_is_not_logged(caplog: LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="chatcv.auth"):
        token = auth.generate_session_token()

    assert isinstance(token, str)
    assert token
    assert token not in caplog.text


def test_valid_invite_code_is_not_logged(
    caplog: LogCaptureFixture, store: ConversationStore, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(auth, "INVITE_CODES", {"valid_test_code": {"active": True}})
    secret = "valid_test_code"
    with caplog.at_level(logging.DEBUG, logger="chatcv.auth"):
        token = auth.authenticate_with_code(code=secret, store=store)

    assert token
    assert isinstance(token, str)
    assert secret not in caplog.text
    assert token not in caplog.text
    assert store.current(token, auth.INVITE_CODES) == secret


def test_invalid_invite_code_is_not_logged(
    caplog: LogCaptureFixture, store: ConversationStore, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(auth, "INVITE_CODES", {})
    secret = "invalid_test_code"
    with caplog.at_level(logging.DEBUG, logger="chatcv.auth"):
        token = auth.authenticate_with_code(code=secret, store=store)

    assert token is None
    assert secret not in caplog.text


def test_current_user_lookup_does_not_log_credentials(
    caplog: LogCaptureFixture, store: ConversationStore, monkeypatch: MonkeyPatch
) -> None:
    session_token = "test-current-session-secret"
    invite_code = "test-current-invite-secret"
    other_session_token = "test-other-session-secret"
    other_invite_code = "test-other-invite-secret"
    store.authenticate(session_token, invite_code, 60)
    store.authenticate(other_session_token, other_invite_code, 60)
    app = FastAPI()
    app.state.conversations = store
    monkeypatch.setattr(auth, "INVITE_CODES", {invite_code: {"active": True}})
    # A real request with a synthetic cookie; no server or HTTP client is needed.
    request = Request(
        {
            "type": "http",
            "app": app,
            "headers": [(b"cookie", f"session_token={session_token}".encode("ascii"))],
        }
    )

    with caplog.at_level(logging.DEBUG, logger="chatcv.auth"):
        user_code = auth.get_current_user(request)

    assert user_code == invite_code
    for secret in (
        session_token,
        invite_code,
        other_session_token,
        other_invite_code,
    ):
        assert secret not in caplog.text


def test_logout_removes_only_its_session_without_logging_credentials(
    caplog: LogCaptureFixture, store: ConversationStore
) -> None:
    session_token = "test-logout-session-secret"
    invite_code = "test-logout-invite-secret"
    other_session_token = "test-unaffected-session-secret"
    other_invite_code = "test-unaffected-invite-secret"
    store.authenticate(session_token, invite_code, 60)
    store.authenticate(other_session_token, other_invite_code, 60)

    with caplog.at_level(logging.DEBUG, logger="chatcv.auth"):
        success = auth.logout_user(session_token, store)

    assert success is True
    assert store.current(session_token, {invite_code: {"active": True}}) is None
    assert (
        store.current(other_session_token, {other_invite_code: {"active": True}})
        == other_invite_code
    )
    for secret in (
        session_token,
        invite_code,
        other_session_token,
        other_invite_code,
    ):
        assert secret not in caplog.text


def test_invalid_logout_preserves_sessions_without_logging_credentials(
    caplog: LogCaptureFixture, store: ConversationStore
) -> None:
    invalid_token = "test-invalid-logout-secret"
    active_token = "test-existing-session-secret"
    invite_code = "test-existing-invite-secret"
    store.authenticate(active_token, invite_code, 60)

    with caplog.at_level(logging.DEBUG, logger="chatcv.auth"):
        success = auth.logout_user(invalid_token, store)

    assert success is False
    assert store.current(active_token, {invite_code: {"active": True}}) == invite_code
    for secret in (invalid_token, active_token, invite_code):
        assert secret not in caplog.text
