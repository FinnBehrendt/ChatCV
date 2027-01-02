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
