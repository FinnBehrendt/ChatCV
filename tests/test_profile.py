import pytest
from fastapi.testclient import TestClient

import main
from app.config import load_config


def test_public_profile_only_exposes_approved_fields(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setattr(main, "config", load_config())
    response = TestClient(main.app).get("/api/v1/profile")
    assert response.status_code == 200
    assert response.json() == {
        "name": "John Doe",
        "role": "Data engineer",
        "bio": "I build **data pipelines** that help transit teams track delays and plan more reliable routes.",
        "topics": ["Python", "SQL", "Airflow", "dbt"],
        "links": [{"label": "Portfolio", "url": "https://example.org/transit"}],
        "photo": None,
        "accent": "jade",
        "actions": ["chat", "overview", "projects"],
        "overview": "I turn raw vehicle logs into daily reports for dispatchers.",
        "projects": "**Route Watch** maps late arrivals across the network.",
    }


def test_switch_profile_hides_disabled_content(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENVIRONMENT", "studio")
    monkeypatch.setattr(main, "config", load_config())
    profile = TestClient(main.app).get("/api/v1/profile").json()
    assert profile["name"] == "Robin Example"
    assert profile["actions"] == ["overview"]
    assert profile["projects"] is None
    assert profile["links"] == []


@pytest.mark.parametrize(
    "values",
    [
        {"links": [{"label": "Site", "url": "javascript:alert(1)"}]},
        {"photo": "//example.org/photo"},
        {"photo": "https://user:pass@example.org/avatar"},
        {"actions": ["projects"]},
        {"actions": ["chat", "chat"]},
        {"topics": [" "]},
        {"internal": "secret"},
    ],
)
def test_invalid_profile_is_rejected(values):
    from app.config import CandidateConfig

    with pytest.raises(ValueError):
        CandidateConfig.model_validate({"profile": values})
