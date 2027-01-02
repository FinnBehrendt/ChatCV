"""Access policies must select the same callers locally and in containers."""

import pytest

from app.config import load_config


@pytest.fixture(autouse=True)
def production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv("INVITE_CODES", raising=False)


def test_production_requires_intentional_access_mode(monkeypatch):
    with pytest.raises(ValueError, match="INVITE_CODES"):
        load_config()
    monkeypatch.setenv("INVITE_CODES", "{}")
    assert load_config().invite_codes == {}


def test_only_configured_invites_and_limits_apply(monkeypatch):
    monkeypatch.setenv("INVITE_CODES", '{"example": {"active": true}}')
    monkeypatch.setenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "12")
    monkeypatch.setenv("RATE_LIMIT_BURST", "2")
    monkeypatch.setenv("JOB_MATCHING_ENABLED", "false")
    settings = load_config()
    assert settings.invite_codes == {"example": {"active": True}}
    assert settings.rate_limit.requests_per_minute == 12
    assert settings.rate_limit.burst_limit == 2
    assert not settings.job_matching_enabled


@pytest.mark.parametrize(
    "invalid", ["bad-json", "[]", '{"secret":{}}', '{"secret":{"active":"false"}}']
)
def test_invalid_access_settings_fail_closed(monkeypatch, invalid):
    monkeypatch.setenv("INVITE_CODES", invalid)
    with pytest.raises(ValueError, match="INVITE_CODES") as caught:
        load_config()
    assert "secret" not in str(caught.value)


def test_local_dotenv_selects_same_production_policy_as_compose(monkeypatch, tmp_path):
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED")
    monkeypatch.delenv("ENVIRONMENT")
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        'ENVIRONMENT=production\nINVITE_CODES={"demo":{"active":true}}\n'
        "RATE_LIMIT_REQUESTS_PER_MINUTE=12\nRATE_LIMIT_BURST=2\nJOB_MATCHING_ENABLED=false\n"
    )
    settings = load_config()
    assert settings.environment == "production"
    assert settings.invite_codes == {"demo": {"active": True}}
    assert settings.rate_limit.requests_per_minute == 12
    assert settings.rate_limit.burst_limit == 2
    assert not settings.job_matching_enabled


@pytest.mark.parametrize("replacement", ['{"new":{"active":true}}', "{}"])
def test_process_replaces_dotenv_invites(monkeypatch, tmp_path, replacement):
    import json

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api import routes
    from app.auth import auth

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED")
    (tmp_path / ".env").write_text('INVITE_CODES={"old":{"active":true}}\n')
    monkeypatch.setenv("INVITE_CODES", replacement)
    codes = load_config().invite_codes
    assert codes == json.loads(replacement)
    monkeypatch.setattr(auth, "INVITE_CODES", codes)
    monkeypatch.setattr(routes.config, "conversation_db", "")
    monkeypatch.setattr(routes, "log_login_event", lambda *args: None)
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        assert client.get("/auth/status").json()["auth_enabled"] is bool(codes)
        assert (
            client.post("/auth/login", json={"invite_code": "old"}).status_code == 401
        )
    app.state.conversations.close()


@pytest.mark.parametrize(
    "entry",
    [
        'old: {active: "false"}',
        "old: {}",
        '"": {active: true}',
        "old: true",
        "42: {active: true}",
    ],
)
def test_invalid_yaml_invites_fail_closed(monkeypatch, tmp_path, entry):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/production.yml").write_text(f"invite_codes:\n  {entry}\n")
    with pytest.raises(ValueError, match="INVITE_CODES"):
        load_config()


def test_yaml_rotation_drops_old_codes_and_respects_disabled(monkeypatch, tmp_path):
    from app.auth import auth

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/base.yml").write_text("invite_codes:\n  old: {active: true}\n")
    (tmp_path / "config/production.yml").write_text(
        "invite_codes:\n  new: {active: false}\n"
    )
    monkeypatch.setattr(auth, "INVITE_CODES", load_config().invite_codes)
    assert not auth.validate_invite_code("new")
    assert not auth.validate_invite_code("old")


@pytest.mark.parametrize("line", ["INVITE_CODES", "INVITE_CODES='broken"])
def test_broken_dotenv_does_not_enable_anonymous_access(monkeypatch, tmp_path, line):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED")
    monkeypatch.setenv("ENVIRONMENT", "development")
    (tmp_path / ".env").write_text(line)
    with pytest.raises(ValueError, match="INVITE_CODES"):
        load_config()
    (tmp_path / ".env").write_text("INVITE_CODES={}")
    assert load_config().invite_codes == {}
