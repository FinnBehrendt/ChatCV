import runpy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from app.config import load_config


@pytest.mark.parametrize("name", ["", "   "])
def test_blank_candidate_name_fails_at_config_load(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENVIRONMENT", "development")
    Path("config").mkdir()
    Path("config/base.yml").write_text(f'candidate:\n  name: "{name}"\n')
    with pytest.raises(ValueError, match="candidate.name"):
        load_config()


@pytest.mark.parametrize("assets", [False, True])
def test_incomplete_build_keeps_chat_available(tmp_path, monkeypatch, assets):
    root = Path(main.__file__).parent
    monkeypatch.chdir(tmp_path)
    Path("static").mkdir()
    Path("templates").symlink_to(root / "templates", target_is_directory=True)
    preview = Path("frontend/dist")
    preview.mkdir(parents=True)
    (preview / "index.html").write_text('<script src="/v2/assets/app.js"></script>')
    if assets:
        (preview / "assets").mkdir()
        (preview / "assets/old.js").touch()

    client = TestClient(runpy.run_path(str(root / "main.py"))["app"])
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    for path in ("/v2", "/v2/"):
        assert client.get(path).status_code == 503


def test_public_profile_only_exposes_approved_fields(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setattr(main, "config", load_config())
    response = TestClient(main.app).get("/api/v1/profile")
    assert response.status_code == 200
    assert response.json() == {
        "architecture_panel": False,
        "name": "John Doe",
        "role": "Data engineer",
        "bio": "I build **data pipelines** that help transit teams track delays and plan more reliable routes.",
        "topics": ["Python", "SQL", "Airflow", "dbt"],
        "links": [{"label": "Portfolio", "url": "https://example.org/transit"}],
        "photo": None,
        "accent": "jade",
        "actions": ["chat", "overview", "projects", "skills", "summary"],
        "overview": "I turn raw vehicle logs into daily reports for dispatchers.",
        "project_options": {"route-watch": "Route Watch"},
        "projects": "**Route Watch** maps late arrivals across the network.",
    }


def test_switch_profile_hides_disabled_content(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENVIRONMENT", "studio")
    monkeypatch.setattr(main, "config", load_config())
    profile = TestClient(main.app).get("/api/v1/profile").json()
    assert profile["architecture_panel"] is False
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
        {"actions": ["summary"]},
        {"actions": ["skills"]},
        {"actions": ["chat", "chat"]},
        {"topics": [" "]},
        {"internal": "secret"},
    ],
)
def test_invalid_profile_is_rejected(values):
    from app.config import CandidateConfig

    with pytest.raises(ValueError):
        CandidateConfig.model_validate({"profile": values})


@pytest.mark.parametrize("options", ["", "    project_options: {}\n"])
def test_profile_override_does_not_inherit_unrelated_project_ids(
    tmp_path, monkeypatch, options
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENVIRONMENT", "demo")
    Path("config").mkdir()
    Path("config/base.yml").write_text(
        "candidate:\n  profile:\n    actions: [chat, projects]\n"
        "    projects: City maps\n    project_options: {maps: City maps}\n"
    )
    Path("config/demo.yml").write_text(
        "candidate:\n  profile:\n    projects: Weather charts\n" + options
    )
    assert load_config().candidate.profile.project_options == {}
