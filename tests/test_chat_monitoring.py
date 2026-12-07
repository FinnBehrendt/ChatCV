import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from typing import Any
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManager
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langsmith import run_trees, utils
from pydantic import ValidationError

import main
from app.api import routes
from app.auth import auth
from app.config import AppConfig
from app.modules import conversations, rag_pipeline
from app.monitoring import chat as monitoring
from app.utils import analytics

INVITE = "sentinel-invite-code"
SESSION = "sentinel-auth-cookie"
COMPANY = "Synthetic Company"
QUESTION = "Which language does the candidate use?"
ANSWER = "The candidate uses Python."
ABSTENTION = "The supplied evidence does not establish a second language."
DOCUMENTS = [
    Document(
        id="sentinel-document-id",
        page_content="Built a Python service.",
        metadata={"source": "cv", "path": "/private/sentinel-file", "page": 42},
    ),
    Document(
        page_content="Maintained the service.",
        metadata={"source": "about_me", "private_key": "sentinel-document-key"},
    ),
    Document(
        page_content="Published an example.",
        metadata={"source": "/private/sentinel-source"},
    ),
]


class MemoryReceiver:
    def __init__(self) -> None:
        self.reports: list[monitoring.ChatReport] = []

    def receive(self, report: monitoring.ChatReport) -> None:
        self.reports.append(report)


@dataclass
class Pilot:
    settings: AppConfig
    receiver: MemoryReceiver
    pipeline: rag_pipeline.ChatRAGPipeline


@pytest.fixture
def pilot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Pilot:
    monkeypatch.setenv("INVITE_CODES", "{}")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    settings = AppConfig(
        _env_file=None,
        monitoring_destination="mlflow",
        LLM_API_KEY="sentinel-model-key",
        EMBEDDING_API_KEY="sentinel-embedding-key",
        LANGSMITH_API_KEY="sentinel-langsmith-key",
        chat_fallback_response="The synthetic model is unavailable.",
    )
    settings.llm.model = "synthetic-chat"
    settings.embedding.model = "synthetic-embed"
    settings.data.analytics_log_path = str(tmp_path / "analytics.log")
    for module in (main, routes, conversations, auth, analytics):
        monkeypatch.setattr(module, "config", settings)
    monkeypatch.setattr(auth, "INVITE_CODES", {})
    monkeypatch.setattr(auth, "active_sessions", {})
    monkeypatch.setattr(main.app.state, "conversations", None, raising=False)

    pipeline = rag_pipeline.ChatRAGPipeline(settings)
    pipeline.qa_chain = RunnableLambda(
        lambda payload: {**payload, "answer": ANSWER, "context": DOCUMENTS}
    )
    monkeypatch.setattr(rag_pipeline, "get_chat_pipeline", lambda: pipeline)
    monkeypatch.setattr(routes, "advanced_analytics", analytics.AdvancedAnalytics())
    receiver = MemoryReceiver()
    monkeypatch.setattr(main.app.state, "chat_report_receiver", receiver, raising=False)
    return Pilot(settings, receiver, pipeline)


@pytest.fixture
def client(pilot: Pilot) -> Iterator[TestClient]:
    with TestClient(
        main.app, base_url="http://localhost", raise_server_exceptions=False
    ) as client:
        yield client


def test_tracking_url_alone_leaves_chat_and_legacy_analytics_unchanged(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MONITORING_DESTINATION", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.invalid")
    settings = AppConfig(_env_file=None)
    assert settings.monitoring_destination == "off"
    pilot.settings.monitoring_destination = settings.monitoring_destination

    with TestClient(main.app, base_url="http://localhost") as client:
        assert client.get("/health").status_code == 200
        response = client.post("/chat", json={"query": QUESTION})
    assert response.status_code == 200
    assert response.json()["answer"]["answer"] == ANSWER
    assert response.json()["completed"] is True
    assert not pilot.receiver.reports
    assert QUESTION in Path(pilot.settings.data.analytics_log_path).read_text()


@pytest.mark.parametrize(
    "setting",
    [
        {"monitoring_sample_percent": -1},
        {"monitoring_sample_percent": 101},
        {"monitoring_destination": "mlflow,langsmith"},
    ],
)
def test_monitoring_settings_reject_invalid_values(setting: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AppConfig(_env_file=None, **setting)


def test_pilot_selects_only_allowed_fields_and_suppresses_parallel_tracing(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, mocker, caplog
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    utils.get_env_var.cache_clear()
    legacy_client = mocker.patch.object(analytics, "LangSmithClient")
    run_post = mocker.patch.object(run_trees.RunTree, "post")
    run_patch = mocker.patch.object(run_trees.RunTree, "patch")
    monkeypatch.setattr(routes, "advanced_analytics", analytics.AdvancedAnalytics())
    monkeypatch.setattr(
        auth,
        "INVITE_CODES",
        {
            INVITE: {
                "company": COMPANY,
                "active": True,
                "recruiter": "sentinel-invitation-metadata",
            }
        },
    )
    mocker.patch.object(auth, "generate_session_token", return_value=SESSION)
    trace_state = []

    def invoke(payload: dict[str, Any]) -> dict[str, Any]:
        trace_state.append(
            (utils.tracing_is_enabled(), CallbackManager.configure().handlers)
        )
        return {
            **payload,
            "answer": ANSWER,
            "context": DOCUMENTS,
            "unrestricted": "sentinel-full-chain-result",
        }

    pilot.pipeline.qa_chain = RunnableLambda(invoke)
    try:
        assert utils.tracing_is_enabled()
        with TestClient(main.app, base_url="http://localhost") as client:
            assert (
                client.post("/auth/login", json={"invite_code": INVITE}).status_code
                == 200
            )
            response = client.post(
                "/chat",
                json={"query": QUESTION, "history": ["sentinel-client-history"]},
                headers={"Authorization": "Bearer sentinel-header-credential"},
            )
            visitor_id = client.cookies["visitor_session"]
            assert client.post("/auth/logout").status_code == 200
        assert utils.tracing_is_enabled()
    finally:
        utils.get_env_var.cache_clear()
    assert response.status_code == 200
    assert response.json()["answer"]["unrestricted"] == "sentinel-full-chain-result"
    assert trace_state == [(False, [])]
    legacy_client.assert_not_called()
    run_post.assert_not_called()
    run_patch.assert_not_called()
    assert "overrides LangSmith tracing and local chat content analytics" in caplog.text
    assert "sentinel-langsmith-key" not in caplog.text
    assert "CHAT," not in Path(pilot.settings.data.analytics_log_path).read_text()

    (report,) = pilot.receiver.reports
    assert UUID(report.request_id).version == 4
    assert report.started_at.utcoffset().total_seconds() == 0
    assert report.latency_ms >= 0
    assert report.company == COMPANY
    assert report.outcome == "completed"
    assert report.selection_reason == "selected"
    assert report.selected
    assert report.versions.chat_model == "synthetic-chat"
    assert report.versions.embedding_model == "synthetic-embed"
    assert len(report.versions.rag_config_fingerprint) == 64
    assert set(asdict(report)) == {
        "request_id",
        "started_at",
        "latency_ms",
        "outcome",
        "selected",
        "selection_reason",
        "versions",
        "company",
        "content",
    }
    assert report.content == monitoring.ChatContent(
        QUESTION,
        ANSWER,
        (
            monitoring.Evidence(1, "Built a Python service.", "cv"),
            monitoring.Evidence(2, "Maintained the service.", "about_me"),
            monitoring.Evidence(3, "Published an example.", None),
        ),
    )
    assert "sentinel-" not in repr(asdict(report))
    assert visitor_id not in repr(asdict(report))


@pytest.mark.parametrize("percent", [0, 100])
def test_sampling_after_admission_and_reset(
    pilot: Pilot, client: TestClient, percent: int, mocker
) -> None:
    pilot.settings.monitoring_sample_percent = percent
    projection = mocker.spy(monitoring, "_select_content")
    first = client.post("/chat", json={"query": "Synthetic history to exclude."})
    assert first.status_code == 200
    follow_up = client.post("/chat", json={"query": QUESTION})
    assert follow_up.status_code == 200
    assert follow_up.json()["answer"]["chat_history"]
    assert client.delete("/chat/conversation").status_code == 204
    after_reset = client.post("/chat", json={"query": QUESTION})
    assert after_reset.status_code == 200
    assert after_reset.json()["answer"]["chat_history"] == []

    first_report, follow_up_report, reset_report = pilot.receiver.reports
    for report in (first_report, reset_report):
        assert report.outcome == "completed"
        assert report.selected == (percent == 100)
        assert report.selection_reason == ("selected" if percent else "sampled_out")
        assert (report.content is not None) == (percent == 100)
        assert report.company is None
    assert projection.call_count == (2 if percent else 0)
    assert follow_up_report.outcome == "completed"
    assert follow_up_report.selection_reason == "follow_up"
    assert follow_up_report.content is None
    assert "Synthetic history" not in repr(follow_up_report)
    assert len({report.request_id for report in pilot.receiver.reports}) == 3


def test_failed_turns_allow_first_turn_retry_and_include_reasoned_abstention(
    pilot: Pilot, client: TestClient
) -> None:
    assert client.post("/chat/conversation").status_code == 204

    def invoke(payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["chat_history"] == []
        if payload["input"] == "Rejected text":
            raise ValueError("sentinel-validation-detail")
        if payload["input"] == "Model error":
            raise RuntimeError("sentinel-model-error")
        return {"answer": ABSTENTION, "context": DOCUMENTS}

    pilot.pipeline.qa_chain = RunnableLambda(invoke)
    validation = client.post("/chat", json={"query": "Rejected text"})
    fallback = client.post("/chat", json={"query": "Model error"})
    for result in (validation, fallback):
        assert result.status_code == 200
        assert result.json()["completed"] is False
    assert validation.json()["answer"]["answer"] == "sentinel-validation-detail"
    assert fallback.json()["answer"]["answer"] == "The synthetic model is unavailable."
    assert client.get("/chat/conversation").json() == {"messages": []}
    retry = client.post("/chat", json={"query": QUESTION})
    assert retry.status_code == 200
    assert retry.json()["answer"]["answer"] == ABSTENTION
    first, second, third = pilot.receiver.reports
    for report in (first, second):
        assert report.outcome == "fallback"
        assert report.selection_reason == "ineligible_outcome"
        assert report.content is None
        assert "sentinel-" not in repr(report)
    assert third.outcome == "completed"
    assert third.content is not None and third.content.answer == ABSTENTION


def test_early_http_rejections_and_unhandled_error_are_technical_only(
    pilot: Pilot, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        auth, "INVITE_CODES", {INVITE: {"active": True, "company": COMPANY}}
    )
    assert client.post("/chat", json={"query": QUESTION}).status_code == 401
    auth.active_sessions[SESSION] = INVITE
    client.cookies.set("session_token", SESSION)
    assert (
        client.post("/chat", json={"other": "sentinel-invalid-body"}).status_code == 422
    )

    client.cookies.set("visitor_session", "sentinel-stale-cookie")
    expired = client.post("/chat", json={"query": QUESTION})
    assert expired.status_code == 409
    assert expired.headers["X-Conversation-Status"] == "expired"
    client.cookies.delete("visitor_session")
    monkeypatch.setattr(
        main.app.state,
        "conversations",
        conversations.ConversationStore(max_turns=3, idle_seconds=60, capacity=1),
    )
    with TestClient(main.app, base_url="http://localhost") as other:
        other.cookies.set("session_token", SESSION)
        assert other.post("/chat/conversation").status_code == 204
        capacity = client.post("/chat", json={"query": QUESTION})
        assert capacity.status_code == 503
        assert capacity.headers["Retry-After"] == "60"
        client.cookies.set("visitor_session", other.cookies["visitor_session"])

    def broken_completion(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("sentinel-unhandled-error")

    monkeypatch.setattr(routes, "get_chat_completion", broken_completion)
    assert client.post("/chat", json={"query": QUESTION}).status_code == 500
    assert [r.outcome for r in pilot.receiver.reports] == [
        "rejected",
        "validation_error",
        "expired",
        "capacity",
        "error",
    ]
    assert all(r.content is None and not r.selected for r in pilot.receiver.reports)
    assert [r.company for r in pilot.receiver.reports] == [None] + [COMPANY] * 4
    assert "sentinel-" not in repr(pilot.receiver.reports)


def test_reset_during_generation_and_parallel_requests(
    pilot: Pilot, client: TestClient
) -> None:
    assert client.post("/chat/conversation").status_code == 204
    started, release = Event(), Event()

    def invoke(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["input"] == "Pending synthetic question":
            started.set()
            assert release.wait(timeout=5)
        return {"answer": ANSWER, "context": []}

    pilot.pipeline.qa_chain = RunnableLambda(invoke)
    with ThreadPoolExecutor() as pool, TestClient(
        main.app, base_url="http://localhost"
    ) as other:
        pending = pool.submit(
            client.post, "/chat", json={"query": "Pending synthetic question"}
        )
        try:
            assert started.wait(timeout=5)
            busy = client.post("/chat", json={"query": QUESTION})
            assert busy.status_code == 409
            assert busy.headers["X-Conversation-Status"] == "busy"
            assert other.post("/chat", json={"query": QUESTION}).status_code == 200
            assert client.delete("/chat/conversation").status_code == 204
        finally:
            release.set()
        discarded = pending.result(timeout=5)
    assert discarded.status_code == 409
    assert discarded.json()["detail"] == "Conversation was reset; answer discarded."
    assert client.get("/chat/conversation").json() == {"messages": []}
    assert client.post("/chat", json={"query": QUESTION}).status_code == 200
    assert [(r.outcome, r.selected) for r in pilot.receiver.reports] == [
        ("busy", False),
        ("completed", True),
        ("reset", False),
        ("completed", True),
    ]


def test_cancelled_http_request_releases_admission_and_reports_once(
    pilot: Pilot, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.post("/chat/conversation").status_code == 204

    async def cancel_request() -> None:
        started = asyncio.Event()
        blocked = asyncio.Event()

        async def hold_worker(*args: Any, **kwargs: Any) -> None:
            started.set()
            await blocked.wait()

        with monkeypatch.context() as patch:
            patch.setattr(routes, "run_in_threadpool", hold_worker)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app),
                base_url="http://localhost",
                cookies=client.cookies,
            ) as async_client:
                pending = asyncio.create_task(
                    async_client.post("/chat", json={"query": QUESTION})
                )
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                finally:
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending

    asyncio.run(cancel_request())
    (aborted,) = pilot.receiver.reports
    assert aborted.outcome == "aborted"
    assert aborted.content is None
    assert client.get("/chat/conversation").json() == {"messages": []}
    assert client.post("/chat", json={"query": QUESTION}).status_code == 200
    assert pilot.receiver.reports[-1].selected


def test_receiver_failure_preserves_http_response_and_turn(
    pilot: Pilot, client: TestClient, mocker, caplog
) -> None:
    receiver = mocker.patch.object(
        pilot.receiver, "receive", side_effect=RuntimeError("sentinel-receiver-error")
    )
    response = client.post("/chat", json={"query": QUESTION})
    assert response.status_code == 200
    assert response.json()["answer"]["answer"] == ANSWER
    assert client.get("/chat/conversation").json()["messages"] == [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": ANSWER},
    ]
    receiver.assert_called_once()
    assert "Chat monitoring recording failed" in caplog.text
    assert "sentinel-receiver-error" not in caplog.text


def test_serialization_error_cannot_export_completed_content(
    pilot: Pilot, client: TestClient, mocker
) -> None:
    projection = mocker.spy(monitoring, "_select_content")
    pilot.pipeline.qa_chain = RunnableLambda(
        lambda payload: {
            "answer": ANSWER,
            "context": DOCUMENTS,
            "not_json_serializable": object(),
        }
    )
    assert client.post("/chat", json={"query": QUESTION}).status_code == 500
    (report,) = pilot.receiver.reports
    assert report.outcome == "error"
    assert report.content is None
    projection.assert_not_called()
