import asyncio
import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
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
from mlflow.entities import Span
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from pydantic import ValidationError

import main
from app.api import routes
from app.auth import auth
from app.config import AppConfig
from app.modules import conversations, guardrails, rag_pipeline
from app.monitoring import chat as monitoring
from app.monitoring import mlflow as live_mlflow
from app.monitoring.export import ChatReportExporter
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
        review_mode="stats",
        monitoring_destination="mlflow",
        monitoring_mlflow_tracking_uri="http://synthetic-tracker.invalid",
        LLM_API_KEY="sentinel-model-key",
        EMBEDDING_API_KEY="sentinel-embedding-key",
        LANGSMITH_API_KEY="sentinel-langsmith-key",
        chat_fallback_response="The synthetic model is unavailable.",
    )
    # Saturation tests exercise the exporter, not the HTTP quota.
    settings.rate_limit.burst_limit = 200
    monkeypatch.setattr(main.app.state, "generation_limiter", None, raising=False)
    settings.llm.model = "synthetic-chat"
    settings.embedding.model = "synthetic-embed"
    settings.data.analytics_log_path = str(tmp_path / "analytics.log")
    for module in (main, routes, conversations, auth, analytics):
        monkeypatch.setattr(module, "config", settings)
    monkeypatch.setattr(auth, "INVITE_CODES", {})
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


@pytest.mark.parametrize("uri", ["", "  "])
def test_enabled_monitoring_requires_a_target_at_startup(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, uri: str
) -> None:
    monkeypatch.setattr(main.app.state, "chat_report_receiver", None)
    pilot.settings.monitoring_mlflow_tracking_uri = uri
    with pytest.raises(ValueError, match="MONITORING_MLFLOW_TRACKING_URI"), TestClient(
        main.app
    ):
        pytest.fail("Missing tracker configuration must fail at startup")


def test_fingerprint_tracks_the_rendered_prompt_only() -> None:
    settings = AppConfig(
        _env_file=None, chat_system_prompt="Help {candidate_name}. {{context}}"
    )
    settings.candidate.name = "Ada"
    first = monitoring.ChatVersions.from_settings(settings)
    settings.candidate.name = "Grace"
    second = monitoring.ChatVersions.from_settings(settings)
    assert first.rag_config_fingerprint != second.rag_config_fingerprint
    settings.chat_system_prompt = "Help Grace. {{context}}"
    assert monitoring.ChatVersions.from_settings(settings) == second
    assert "Grace" not in repr(second)


def test_tracking_url_alone_leaves_chat_and_legacy_analytics_unchanged(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MONITORING_DESTINATION", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.invalid")
    settings = AppConfig(_env_file=None)
    assert settings.monitoring_destination == "off"
    pilot.settings.monitoring_destination = settings.monitoring_destination
    pilot.settings.monitoring_mlflow_tracking_uri = "http://tracking.invalid"
    _mlflow_transport(
        monkeypatch, lambda _request: pytest.fail("unexpected tracker access")
    )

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
    main.app.state.conversations.authenticate(SESSION, INVITE, 3600)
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
    main.app.state.conversations.authenticate(SESSION, INVITE, 3600)
    with closing(TestClient(main.app, base_url="http://localhost")) as other:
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
    with ThreadPoolExecutor() as pool, closing(
        TestClient(main.app, base_url="http://localhost")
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


def _use_live_receiver(pilot: Pilot, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main.app.state, "chat_report_receiver", None)


def _mlflow_transport(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda _transport, request: handler(request),
    )


def _active_live_experiment(request: httpx.Request) -> httpx.Response:
    assert request.url.path == "/api/2.0/mlflow/experiments/get-by-name"
    assert request.url.params["experiment_name"] == live_mlflow.LIVE_EXPERIMENT
    return httpx.Response(
        200, json={"experiment": {"experiment_id": "42", "lifecycle_stage": "active"}}
    )


def _span_from_export(request: httpx.Request) -> Span:
    assert request.url.path == "/v1/traces"
    assert request.headers["x-mlflow-experiment-id"] == "42"
    data = ExportTraceServiceRequest.FromString(request.content)
    (resource,) = data.resource_spans
    (scope,) = resource.scope_spans
    (root,) = scope.spans
    assert not root.parent_span_id
    return Span.from_otel_proto(root)


def _acknowledge_export() -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "application/x-protobuf"})


@pytest.mark.parametrize("versioned", [False, True])
def test_tracker_startup_outage_and_recovery_preserve_conversation(
    versioned, pilot: Pilot, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    from app import review

    pilot.settings.conversation_db = str(
        Path(pilot.settings.data.analytics_log_path).with_suffix(".db")
    )
    pilot.settings.review_mode = "questions"
    monkeypatch.setattr(review, "config", pilot.settings)
    _use_live_receiver(pilot, monkeypatch)
    failed = Event()
    recovered = Event()
    posted: list[Span] = []
    calls: list[str] = []
    available = Event()

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        if not available.is_set():
            failed.set()
            raise httpx.ConnectError("sentinel-tracker-error", request=request)
        if request.method == "GET":
            return _active_live_experiment(request)
        posted.append(_span_from_export(request))
        recovered.set()
        return _acknowledge_export()

    _mlflow_transport(monkeypatch, handle)

    with TestClient(main.app, base_url="http://localhost") as client:
        assert client.get("/health").status_code == 200
        assert calls == []
        pilot.settings.candidate.profile.actions = ["chat"]
        if versioned:
            identifier = client.post(CHATS).json()["id"]

        def ask(text):
            if versioned:
                return client.post(MESSAGES, json=question(identifier, text, text=text))
            return client.post("/chat", json={"query": text})

        first = ask(QUESTION)
        assert first.status_code == 200
        assert (
            first.json()["text"] if versioned else first.json()["answer"]["answer"]
        ) == ANSWER
        assert failed.wait(3)
        if versioned:
            assert (
                client.put(
                    f"{CHATS}/{identifier}/review",
                    json={
                        "enabled": True,
                        "client_message_id": first.json()["client_message_id"],
                    },
                ).status_code
                == 204
            )
            assert review.report()["items"] == [{"question": QUESTION}]
        assert client.get("/chat/conversation").json()["messages"] == [
            {"role": "user", "content": QUESTION},
            {"role": "assistant", "content": ANSWER},
        ]

        available.set()
        assert ask("Synthetic follow-up").status_code == 200
        assert recovered.wait(3)

    assert calls == ["GET", "GET", "POST"]
    (root,) = posted
    assert root.inputs is None and root.outputs is None
    assert root.attributes["mlflow.traceTag.chatcv.selected"] == "false"
    assert root.attributes["mlflow.traceTag.chatcv.selection_reason"] == "follow_up"
    assert "Chat trace export failed (total failed: 1)" in caplog.text
    assert "Chat trace export recovered" in caplog.text
    assert "sentinel-tracker-error" not in caplog.text


def test_blocked_export_does_not_delay_chat_and_drops_on_saturation(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    _use_live_receiver(pilot, monkeypatch)
    monkeypatch.setattr(
        main, "ChatReportExporter", lambda sink: ChatReportExporter(sink, capacity=1)
    )
    entered = Event()
    release = Event()
    second_export = Event()
    posted: list[Span] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _active_live_experiment(request)
        posted.append(_span_from_export(request))
        if len(posted) == 1:
            entered.set()
            assert release.wait(5)
        else:
            second_export.set()
        return _acknowledge_export()

    _mlflow_transport(monkeypatch, handle)
    # A controlled request clock makes it possible to assert the exact span
    # duration after exporting at a later time.
    ticks = iter([100.0, 100.125, 102.0, 102.25, 104.0, 104.375])
    monkeypatch.setattr(monitoring, "monotonic", lambda: next(ticks))

    with TestClient(main.app, base_url="http://localhost") as client:
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:

                def chat() -> httpx.Response:
                    return client.post("/chat", json={"query": QUESTION})

                assert executor.submit(chat).result(timeout=3).status_code == 200
                assert entered.wait(3)
                assert executor.submit(chat).result(timeout=3).status_code == 200
                assert executor.submit(chat).result(timeout=3).status_code == 200
            finally:
                release.set()
        assert second_export.wait(3)

    first, follow_up = posted
    assert first.end_time_ns - first.start_time_ns == 125_000_000
    assert follow_up.end_time_ns - follow_up.start_time_ns == 250_000_000
    assert abs(first.start_time_ns / 1e9 - datetime.now(UTC).timestamp()) < 15
    assert first.trace_id != follow_up.trace_id
    assert first.inputs == {"question": QUESTION}
    assert first.outputs == {
        "answer": ANSWER,
        "evidence": [
            {"position": 1, "text": DOCUMENTS[0].page_content},
            {"position": 2, "text": DOCUMENTS[1].page_content},
            {"position": 3, "text": DOCUMENTS[2].page_content},
        ],
    }
    assert first.attributes[live_mlflow.EVIDENCE_SOURCES_ATTRIBUTE] == {
        "1": "cv",
        "2": "about_me",
    }
    assert first.attributes[f"mlflow.traceTag.{live_mlflow.JUDGE_INPUT_TAG}"] == (
        live_mlflow.JUDGE_INPUT_SCHEMA
    )
    assert follow_up.outputs is None
    assert f"mlflow.traceTag.{live_mlflow.JUDGE_INPUT_TAG}" not in follow_up.attributes
    assert first.attributes["mlflow.traceTag.chatcv.selected"] == "true"
    assert "sentinel-" not in str(first.to_dict())
    assert "Chat trace queue full (total dropped: 1)" in caplog.text


def test_shutdown_is_bounded_even_when_tracker_never_responds(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    _use_live_receiver(pilot, monkeypatch)
    entered = Event()
    release = Event()

    def handle(request: httpx.Request) -> httpx.Response:
        entered.set()
        release.wait(6)
        return httpx.Response(503)

    _mlflow_transport(monkeypatch, handle)

    exporter: ChatReportExporter | None = None
    try:
        with TestClient(main.app, base_url="http://localhost") as client:
            assert client.post("/chat", json={"query": QUESTION}).status_code == 200
            assert entered.wait(3)
            assert client.post("/chat", json={"query": QUESTION}).status_code == 200
            exporter = main.app.state.chat_report_exporter
            started = time.monotonic()
        assert time.monotonic() - started < 3
        assert "discarded at shutdown: 1, worker still active: True" in caplog.text
        assert main.app.state.chat_report_receiver is None
    finally:
        release.set()
        # Let the background worker unwind within the test fixture's lifetime.
        if exporter is not None:
            exporter.close()


CHATS = "/api/v1/conversations"


def test_v2_conversations_belong_to_one_visitor(client, pilot):
    pilot.settings.candidate.profile.actions = ["chat"]
    assert client.get(CHATS).json() == []
    first = client.post(CHATS)
    assert first.status_code == 201
    assert first.headers["cache-control"] == "no-store"
    identifier = first.json()["id"]
    assert identifier != client.cookies["visitor_session"]
    second = client.post(CHATS).json()
    assert second["id"] != identifier
    assert client.get(CHATS).json() == [{"id": identifier}, {"id": second["id"]}]
    path = f"{CHATS}/{identifier}"
    assert client.get(path).json() == {
        "id": identifier,
        "turns": [],
        "review": {"mode": "stats", "questions": [], "full": False},
    }
    other = TestClient(main.app, base_url="http://localhost")
    other.post(CHATS)
    assert other.get(path).status_code == other.delete(path).status_code == 404
    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404
    assert client.get(CHATS).json() == [{"id": second["id"]}]


def test_v2_requires_auth_and_enabled_chat(client, pilot, monkeypatch):
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    path = f"{CHATS}/{identifier}"
    monkeypatch.setattr(auth, "INVITE_CODES", {INVITE: {"active": True}})
    for method, url in [
        ("post", CHATS),
        ("get", CHATS),
        ("get", path),
        ("delete", path),
    ]:
        assert client.request(method, url).status_code == 401
    assert client.post("/auth/login", json={"invite_code": INVITE}).is_success
    assert client.get(path).status_code == 404
    pilot.settings.candidate.profile.actions = []
    assert client.post(CHATS).status_code == 403
    assert client.get(CHATS).status_code == 403


def test_legacy_clear_keeps_the_replacement_current(client, pilot):
    pilot.settings.candidate.profile.actions = ["chat"]
    first = client.post(CHATS).json()["id"]
    second = client.post(CHATS).json()["id"]
    answer = client.post(MESSAGES, json=question(second))
    assert answer.status_code == 200
    assert client.post("/chat/conversation").status_code == 204

    for _ in range(2):
        assert client.delete("/chat/conversation").status_code == 204
        assert client.get("/chat/conversation").json() == {"messages": []}
        assert client.post("/chat", json={"query": QUESTION}).status_code == 200
        assert client.get(f"{CHATS}/{second}").json()["turns"] == [answer.json()]
    assert client.get(f"{CHATS}/{first}").status_code == 404


def test_legacy_expiry_requires_retry_without_switching_chats(
    client, pilot, monkeypatch
):
    now = 0
    monkeypatch.setattr(conversations, "monotonic", lambda: now)
    pilot.settings.candidate.profile.actions = ["chat"]
    assert client.post("/chat/conversation").status_code == 204
    now += pilot.settings.conversation_idle_minutes * 30
    second = client.post(CHATS).json()["id"]
    now *= 2
    assert client.get(CHATS).json() == [{"id": second}]

    expired = client.get("/chat/conversation")
    assert expired.headers["X-Conversation-Status"] == "expired"
    assert expired.json() == {"messages": []}
    rejected = client.post("/chat", json={"query": QUESTION})
    assert rejected.status_code == 409
    assert rejected.headers["X-Conversation-Status"] == "expired"
    assert client.post("/chat", json={"query": QUESTION}).status_code == 200
    assert client.get(f"{CHATS}/{second}").json()["turns"] == []


def test_v2_expiry_does_not_refresh_on_read_or_discard_other_chats(
    client, pilot, monkeypatch
):
    now = 0
    monkeypatch.setattr(conversations, "monotonic", lambda: now)
    pilot.settings.candidate.profile.actions = ["chat"]
    first = client.post(CHATS).json()["id"]
    now += pilot.settings.conversation_idle_minutes * 30
    second = client.post(CHATS).json()["id"]
    assert client.get(f"{CHATS}/{first}").is_success
    now *= 2
    assert client.get(f"{CHATS}/{first}").headers["x-conversation-status"] == "expired"
    assert client.get(CHATS).json() == [{"id": second}]
    assert client.post("/chat", json={"query": QUESTION}).status_code == 200
    assert client.get(f"{CHATS}/{second}").json()["turns"][0]["text"] == ANSWER
    third = client.post(CHATS).json()["id"]
    assert client.delete("/chat/conversation").is_success
    assert client.get(f"{CHATS}/{second}").status_code == 404
    assert client.get(f"{CHATS}/{third}").is_success
    client.post("/auth/logout")
    assert client.get(f"{CHATS}/{third}").status_code == 404


STREAM = {"Accept": "application/x-ndjson"}
MESSAGES = "/api/v1/messages"


def question(identifier, key="example-1", **changes):
    return {
        "action": "question",
        "conversation_id": identifier,
        "client_message_id": key,
        "text": QUESTION,
        **changes,
    }


def test_v2_question_returns_only_public_fields_and_restores_sources(client, pilot):
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    result = client.post(MESSAGES, json=question(identifier))
    assert result.status_code == 200
    request_id = str(UUID(result.headers["x-request-id"]))
    assert result.json() == {
        "type": "answer",
        "request_id": request_id,
        "client_message_id": "example-1",
        "question": QUESTION,
        "project_id": None,
        "text": ANSWER,
        "sources": [
            {"label": "Resume", "url": "/resume"},
            {"label": "Candidate notes", "url": None},
        ],
    }
    assert client.get(f"{CHATS}/{identifier}").json()["turns"] == [result.json()]
    assert client.get("/chat/conversation").json()["messages"][1]["content"] == ANSWER
    assert "sentinel" not in result.text


def test_v2_only_completed_submissions_consume_the_client_id(client, pilot):
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    payload = question(identifier)
    other = TestClient(main.app, base_url="http://localhost")
    assert other.post(MESSAGES, json=payload).status_code == 404
    for changes in [{"action": "job_match"}, {"model": "other"}, {"text": " "}]:
        assert client.post(MESSAGES, json=payload | changes).status_code == 422
    calls = []

    def invoke(data):
        calls.append(data["input"])
        if len(calls) == 1:
            raise ValueError("sentinel-internal")
        return {"answer": ANSWER, "context": DOCUMENTS}

    pilot.pipeline.qa_chain = RunnableLambda(invoke)
    failed = client.post(MESSAGES, json=payload)
    assert failed.status_code == 502
    assert "sentinel" not in failed.text
    assert client.get(f"{CHATS}/{identifier}").json()["turns"] == []
    edited = payload | {"text": "What about SQL?"}
    assert client.post(MESSAGES, json=edited).is_success
    assert client.post(MESSAGES, json=payload).status_code == 409
    assert calls == [QUESTION, "What about SQL?"]
    assert pilot.receiver.reports[-3].outcome == "fallback"
    assert pilot.receiver.reports[-2].selected


@pytest.mark.parametrize(
    "documents", [[], [Document(page_content=" ", metadata={"source": "cv"})]]
)
@pytest.mark.parametrize("streaming", [False, True])
def test_v2_without_evidence_discards_the_claim_before_commit(
    client, pilot, documents, streaming
):
    pilot.settings.candidate.profile.actions = ["chat"]
    if streaming:
        client.headers.update(STREAM)
    identifier = client.post(CHATS).json()["id"]
    pilot.pipeline.qa_chain = RunnableLambda(
        lambda data: {"answer": "Unsupported claim", "context": documents}
    )
    result = client.post(MESSAGES, json=question(identifier))
    if streaming:
        assert "Unsupported claim" not in result.text
    turn = (
        result.json()
        if not streaming
        else json.loads(result.text.splitlines()[2])["turn"]
    )
    assert (
        turn["text"]
        == "The retrieved documents do not provide evidence for this question."
    )
    assert turn["sources"] == []
    assert "Unsupported" not in client.get("/chat/conversation").text


def test_v2_only_enabled_project_ids_can_supply_context(client, pilot):
    profile = pilot.settings.candidate.profile
    profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    payload = question(identifier, project_id="route-watch")
    assert client.post(MESSAGES, json=payload).status_code == 422
    profile.actions.append("projects")
    profile.projects = "A transit monitor"
    assert client.get("/api/v1/profile").json()["project_options"] == {}
    profile.project_options = {"route-watch": "Route Watch"}
    assert (
        client.post(MESSAGES, json=payload | {"project_id": "unknown"}).status_code
        == 422
    )
    inputs = []

    def answer(data):
        inputs.append(data)
        return {"answer": ANSWER, "context": DOCUMENTS}

    pilot.pipeline.qa_chain = RunnableLambda(answer)
    first = client.post(MESSAGES, json=payload).json()
    assert first["project_id"] == "route-watch"
    assert first["question"] == QUESTION
    assert "Route Watch" in inputs[0]["input"]
    assert client.post(MESSAGES, json=question(identifier, "next")).is_success
    assert inputs[1]["input"] == QUESTION
    assert "Route Watch" in inputs[1]["chat_history"][0].content
    profile.actions.remove("projects")
    assert client.get("/api/v1/profile").json()["project_options"] == {}
    assert (
        client.post(
            MESSAGES, json=question(identifier, "disabled", project_id="route-watch")
        ).status_code
        == 422
    )


@pytest.mark.parametrize("percent", [0, 100])
def test_v2_monitoring_correlates_each_attempt_and_samples_only_standalone_questions(
    client, pilot, percent
):
    profile = pilot.settings.candidate.profile
    profile.actions = ["chat", "projects"]
    profile.project_options = {"map": "Map project"}
    pilot.settings.monitoring_sample_percent = percent
    identifier = client.post(CHATS).json()["id"]
    first = client.post(MESSAGES, json=question(identifier))
    follow = client.post(MESSAGES, json=question(identifier, "next"))
    duplicate = client.post(MESSAGES, json=question(identifier))
    invalid = client.post(MESSAGES, json={})
    other = client.post(CHATS).json()["id"]
    contextual = client.post(MESSAGES, json=question(other, project_id="map"))
    reports = pilot.receiver.reports
    assert len(reports) == 5
    assert reports[-1].selection_reason == "project_context"
    assert [r.request_id for r in reports] == [
        response.headers["x-request-id"]
        for response in (first, follow, duplicate, invalid, contextual)
    ]
    assert [r.outcome for r in reports] == [
        "completed",
        "completed",
        "rejected",
        "validation_error",
        "completed",
    ]
    assert reports[0].selected == (percent == 100)
    assert all(not r.selected and r.content is None for r in reports[1:])
    if percent:
        assert reports[0].content.question == QUESTION
        assert reports[0].content.answer == ANSWER


@pytest.mark.parametrize("streaming", [False, True])
def test_v2_rejected_input_is_reported_as_a_validation_error(client, pilot, streaming):
    pilot.settings.candidate.profile.actions = ["chat"]
    if streaming:
        client.headers.update(STREAM)
    identifier = client.post(CHATS).json()["id"]

    def reject(data):
        raise guardrails.QueryRejected("Please rephrase your question")

    pilot.pipeline.qa_chain = RunnableLambda(reject)
    response = client.post(MESSAGES, json=question(identifier))
    if streaming:
        frames = [json.loads(line) for line in response.iter_lines()]
        assert [f["event"] for f in frames] == ["start", "progress", "error"]
        assert frames[-1]["detail"] == "Please rephrase your question"
        assert frames[-1]["status"] == 422
    else:
        assert response.status_code == 422
        assert response.json() == {"detail": "Please rephrase your question"}
    (report,) = pilot.receiver.reports
    assert report.outcome == "validation_error" and report.content is None


def test_v2_unavailable_pipeline_returns_a_correlated_safe_error(
    client, pilot, monkeypatch, caplog
):
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]

    def unavailable():
        raise RuntimeError("sentinel-private-path")

    monkeypatch.setattr(rag_pipeline, "get_chat_pipeline", unavailable)
    response = client.post(MESSAGES, json=question(identifier))
    assert response.status_code == 502
    assert "sentinel" not in response.text
    (report,) = pilot.receiver.reports
    assert response.headers["x-request-id"] == report.request_id
    assert report.outcome == "error" and report.content is None
    (record,) = [r for r in caplog.records if report.request_id in r.getMessage()]
    assert record.exc_info and record.exc_info[0] is RuntimeError
    assert client.get(f"{CHATS}/{identifier}").json()["turns"] == []


@pytest.mark.parametrize("streaming", [False, True])
def test_summary_and_follow_up_are_ineligible_for_live_review(
    client, pilot, monkeypatch, streaming
):
    pilot.settings.candidate.profile.actions = ["chat", "summary"]
    pilot.settings.monitoring_sample_percent = 100
    monkeypatch.setattr(
        routes,
        "get_auto_summary",
        lambda *args, **kwargs: {"summary_md": "Transit specialist"},
    )
    history = []

    def answer(payload):
        history.extend(message.content for message in payload["chat_history"])
        return {**payload, "answer": ANSWER, "context": DOCUMENTS}

    pilot.pipeline.qa_chain = RunnableLambda(answer)
    if streaming:
        client.headers.update(STREAM)
    identifier = client.post(CHATS).json()["id"]
    result = client.post(
        MESSAGES,
        json={
            "action": "summary",
            "conversation_id": identifier,
            "client_message_id": "brief",
            "style": "bullet",
        },
    )
    assert result.status_code == 200
    follow_up = client.post(MESSAGES, json=question(identifier))
    assert follow_up.status_code == 200
    if streaming:
        for response in (result, follow_up):
            assert json.loads(response.text.splitlines()[-1]) == {"event": "complete"}
    assert history == ["Generate a professional summary", "Transit specialist"]
    assert [(r.outcome, r.selection_reason) for r in pilot.receiver.reports] == [
        ("completed", "summary"),
        ("completed", "follow_up"),
    ]
    assert all(
        not report.selected and report.content is None
        for report in pilot.receiver.reports
    )


def test_v2_contract_requires_request_id_and_errors_keep_it_with_monitoring_off(
    client, pilot
):
    pilot.settings.monitoring_destination = "off"
    pilot.settings.candidate.profile.actions = []
    response = client.post(MESSAGES, json=question("unknown"))
    assert response.status_code == 403
    assert UUID(response.headers["x-request-id"])
    assert not pilot.receiver.reports
    schema = client.get("/openapi.json").json()["components"]["schemas"]["Turn"]
    assert "request_id" in schema["required"]


def test_stream_matches_json_and_reports_once(client, pilot):
    pilot.settings.candidate.profile.actions = ["chat"]
    expected = client.post(
        MESSAGES, json=question(client.post(CHATS).json()["id"])
    ).json()
    identifier = client.post(CHATS).json()["id"]
    response = client.post(MESSAGES, json=question(identifier), headers=STREAM)
    assert response.headers["content-type"] == "application/x-ndjson"
    events = [json.loads(line) for line in response.iter_lines()]
    assert [event["event"] for event in events] == [
        "start",
        "progress",
        "content",
        "complete",
    ]
    expected["request_id"] = response.headers["x-request-id"]
    assert events[2]["turn"] == expected
    assert client.get(f"{CHATS}/{identifier}").json()["turns"] == [expected]
    assert len(pilot.receiver.reports) == 2
    assert pilot.receiver.reports[-1].selected


async def stream_asgi(request, disconnected, send):
    body = request.content

    async def receive():
        nonlocal body
        if body:
            data, body = body, b""
            return {"type": "http.request", "body": data}
        await disconnected()
        return {"type": "http.disconnect"}

    await main.app(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "POST",
            "scheme": "http",
            "path": MESSAGES,
            "query_string": b"",
            "headers": [(k.lower(), v) for k, v in request.headers.raw],
            "state": {},
        },
        receive,
        send,
    )


def test_stream_disconnect_revokes_commit_and_allows_immediate_retry(client, pilot):
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    payload = question(identifier)
    started, release, returned = Event(), Event(), Event()

    def delayed(data):
        started.set()
        assert release.wait(timeout=5)
        returned.set()
        return {"answer": "Discard me", "context": DOCUMENTS}

    pilot.pipeline.qa_chain = RunnableLambda(delayed)
    request = client.build_request("POST", MESSAGES, headers=STREAM, json=payload)
    frames = []

    async def disconnected():
        assert await asyncio.to_thread(started.wait, 3)

    async def send(message):
        if message.get("body"):
            frames.append(json.loads(message["body"]))

    try:
        asyncio.run(asyncio.wait_for(stream_asgi(request, disconnected, send), 4))
        assert [f.get("event") for f in frames] == ["start", "progress"], frames
        (report,) = pilot.receiver.reports
        assert report.outcome == "aborted" and report.content is None
        assert client.get(f"{CHATS}/{identifier}").json()["turns"] == []
        pilot.pipeline.qa_chain = RunnableLambda(
            lambda data: {"answer": ANSWER, "context": DOCUMENTS}
        )
        assert client.post(MESSAGES, json=payload).status_code == 200
        assert pilot.receiver.reports[-1].selected
    finally:
        release.set()
    assert returned.wait(timeout=3)
    assert "Discard me" not in client.get(f"{CHATS}/{identifier}").text


def test_slow_stream_consumer_does_not_hold_admission(client, pilot):
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    request = client.build_request(
        "POST", MESSAGES, headers=STREAM, json=question(identifier)
    )
    frames = []

    async def slow_send(message):
        if not message.get("body"):
            return
        frame = json.loads(message["body"])
        frames.append(frame["event"])
        if frame["event"] == "content":
            transcript = await asyncio.to_thread(client.get, f"{CHATS}/{identifier}")
            assert transcript.json()["turns"] == [frame["turn"]]
            follow_up = await asyncio.to_thread(
                client.post, MESSAGES, json=question(identifier, "next")
            )
            assert follow_up.status_code == 200

    asyncio.run(
        asyncio.wait_for(stream_asgi(request, asyncio.Event().wait, slow_send), 5)
    )
    assert frames == ["start", "progress", "content", "complete"]
    assert len(pilot.receiver.reports) == 2
    assert sum(report.selected for report in pilot.receiver.reports) == 1


@pytest.mark.parametrize(
    ("accept", "media"),
    [
        ("*/*", "application/json"),
        ("application/x-ndjson;q=0", "application/json"),
        ("application/json, application/x-ndjson", "application/json"),
        ("application/json;q=0.1, application/x-ndjson;q=0.8", "application/x-ndjson"),
    ],
)
def test_stream_requires_an_explicit_preference(client, pilot, accept, media):
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    response = client.post(
        MESSAGES, json=question(identifier), headers={"Accept": accept}
    )
    assert response.headers["content-type"] == media
    assert "Accept" in response.headers["vary"]


def test_only_owner_can_stop_pending_stream_before_review_or_scoring(client, pilot):
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    started, release = Event(), Event()
    frames = []

    def delayed(data):
        started.set()
        assert release.wait(timeout=5)
        return {"answer": ANSWER, "context": DOCUMENTS}

    pilot.pipeline.qa_chain = RunnableLambda(delayed)
    request = client.build_request(
        "POST", MESSAGES, headers=STREAM, json=question(identifier)
    )

    async def send(message):
        if message.get("body"):
            frames.append(json.loads(message["body"]))

    async def run():
        pending = asyncio.create_task(stream_asgi(request, asyncio.Event().wait, send))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            path = f"{CHATS}/{identifier}/streams/{frames[0]['request_id']}"
            other = TestClient(main.app, base_url="http://localhost")
            other.post(CHATS)
            assert other.delete(path).status_code == 404
            assert client.delete(path).status_code == 204
            await asyncio.wait_for(pending, 2)
        finally:
            release.set()

    asyncio.run(run())
    assert [f["event"] for f in frames] == ["start", "progress", "error"]
    assert frames[-1]["code"] == "aborted"
    (report,) = pilot.receiver.reports
    assert report.outcome == "aborted" and report.content is None
    transcript = client.get(f"{CHATS}/{identifier}").json()
    assert transcript["turns"] == [] and transcript["review"]["questions"] == []


@pytest.mark.parametrize("streaming", [False, True])
def test_rejected_summary_never_reaches_transport_or_history(
    client, pilot, monkeypatch, streaming
):
    from app.modules.guardrails import QueryValidator

    pilot.settings.candidate.profile.actions = ["chat", "summary"]
    identifier = client.post(CHATS).json()["id"]
    monkeypatch.setattr(
        routes,
        "get_auto_summary",
        lambda *args, **kwargs: {"summary_md": "hidden rejected model output"},
    )

    def reject(self, text):
        raise ValueError("private rejection")

    monkeypatch.setattr(QueryValidator, "validate_response_output", reject)
    result = client.post(
        MESSAGES,
        headers=STREAM if streaming else {},
        json={
            "action": "summary",
            "conversation_id": identifier,
            "client_message_id": "brief",
            "style": "bullet",
        },
    )
    assert "hidden rejected model output" not in result.text
    if streaming:
        assert json.loads(result.text.splitlines()[-1])["event"] == "error"
    else:
        assert result.status_code == 502
    assert client.get(f"{CHATS}/{identifier}").json()["turns"] == []


@pytest.mark.parametrize(
    "stages, queued", [(False, False), (True, False), (True, True)]
)
def test_stop_before_admission_prevents_inference(
    client, pilot, monkeypatch, stages, queued
):
    pilot.settings.candidate.profile.actions = ["chat", "summary"]
    identifier = client.post(CHATS).json()["id"]
    request = client.build_request(
        "POST", MESSAGES, headers=STREAM, json=question(identifier)
    )
    if stages:
        request.headers["X-ChatCV-Progress"] = "stages"
    called = Event()

    def model(*args, **kwargs):
        called.set()
        raise AssertionError("Cancelled request started inference")

    monkeypatch.setattr(routes, "get_chat_completion", model)
    frames = []
    stops = []

    def stop():
        path = f"{CHATS}/{identifier}/streams/{frames[0]['request_id']}"
        stops.append(client.delete(path).status_code)

    async def send(message):
        if message.get("body"):
            frames.append(json.loads(message["body"]))
            if len(frames) == 2:
                if queued:
                    # Run after the write returns, before the producer task starts.
                    asyncio.get_running_loop().call_soon(stop)
                else:
                    stop()

    asyncio.run(stream_asgi(request, asyncio.Event().wait, send))
    assert stops == [204]
    assert not called.is_set()
    assert not main.app.state.conversations.streams
    assert client.get(f"{CHATS}/{identifier}").json()["turns"] == []
    (report,) = pilot.receiver.reports
    assert report.outcome == "aborted" and not report.selected
    if stages:
        assert frames[-2] == {
            "event": "progress",
            "stage": "request",
            "status": "cancelled",
        }
    assert frames[-1]["code"] == "aborted"


def test_stop_after_commit_preserves_result_and_monitoring(client, pilot, monkeypatch):
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    request = client.build_request(
        "POST",
        MESSAGES,
        headers={**STREAM, "X-ChatCV-Progress": "stages"},
        json=question(identifier),
    )
    release = Event()
    publish = rag_pipeline.report

    def pause_after_commit(stage, status):
        publish(stage, status)
        if (stage, status) == ("history", "completed"):
            assert release.wait(5)

    monkeypatch.setattr(rag_pipeline, "report", pause_after_commit)
    frames = []

    async def send(message):
        if not message.get("body"):
            return
        frame = json.loads(message["body"])
        frames.append(frame)
        if (frame.get("stage"), frame.get("status")) == ("history", "completed"):
            try:
                path = f"{CHATS}/{identifier}/streams/{frames[0]['request_id']}"
                assert client.delete(path).status_code == 204
            finally:
                release.set()

    asyncio.run(stream_asgi(request, asyncio.Event().wait, send))
    assert release.is_set()
    assert frames[-3] == {
        "event": "progress",
        "stage": "request",
        "status": "completed",
    }
    assert frames[-1]["event"] == "complete"
    assert client.get(f"{CHATS}/{identifier}").json()["turns"] == [frames[-2]["turn"]]
    (report,) = pilot.receiver.reports
    assert report.outcome == "completed" and report.selected


def test_panel_reports_only_work_performed_by_this_request(client, pilot, monkeypatch):
    from unittest.mock import Mock

    pipeline = pilot.pipeline
    monkeypatch.setattr(
        pipeline,
        "config",
        pilot.settings.model_copy(
            update={"chat_system_prompt": "Help {candidate_name}. {{context}}"}
        ),
    )
    monkeypatch.setattr(pipeline, "qa_chain", None)
    store = Mock()
    store.as_retriever.return_value = Mock(search_kwargs={})
    monkeypatch.setattr(pipeline.vectorstore_manager, "get_vectorstore", lambda: store)
    monkeypatch.setattr(pipeline.model_provider, "get_language_model", lambda: None)
    monkeypatch.setattr(
        rag_pipeline,
        "create_history_aware_retriever",
        lambda **kwargs: RunnableLambda(lambda payload: DOCUMENTS),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "create_stuff_documents_chain",
        lambda *args: RunnableLambda(lambda payload: ANSWER),
    )
    pilot.settings.candidate.profile.actions = ["chat"]
    identifier = client.post(CHATS).json()["id"]
    response = client.post(
        MESSAGES,
        json=question(identifier),
        headers={**STREAM, "X-ChatCV-Progress": "stages"},
    )
    frames = [json.loads(line) for line in response.iter_lines()]
    assert frames[1:-2] == [
        {"event": "progress", "stage": stage, "status": status}
        for stage, status in [
            ("request", "active"),
            ("retrieval", "active"),
            ("retrieval", "completed"),
            ("answer", "active"),
            ("answer", "completed"),
            ("history", "active"),
            ("history", "completed"),
            ("request", "completed"),
        ]
    ]


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("detailed", [False, True])
def test_summary_progress_protocol(client, pilot, monkeypatch, fail, detailed):
    pilot.settings.candidate.profile.actions = ["chat", "summary"]
    monkeypatch.setattr(
        routes,
        "get_auto_summary",
        lambda *args, **kwargs: (
            {"error": "private"} if fail else {"summary_md": ANSWER}
        ),
    )
    response = client.post(
        MESSAGES,
        json={
            "conversation_id": client.post(CHATS).json()["id"],
            "client_message_id": "sample",
            "action": "summary",
            "style": "bullet",
        },
        headers={**STREAM, "X-ChatCV-Progress": "stages"} if detailed else STREAM,
    )
    frames = [json.loads(line) for line in response.iter_lines()]
    assert frames[-1]["event"] == ("error" if fail else "complete")
    progress = [frame for frame in frames if frame["event"] == "progress"]
    if not detailed:
        assert progress == [{"event": "progress"}]
        return
    stages = [(frame["stage"], frame["status"]) for frame in progress]
    assert stages == [
        ("request", "active"),
        ("retrieval", "skipped"),
        ("summary", "active"),
        ("summary", "failed" if fail else "completed"),
        *([] if fail else [("history", "active"), ("history", "completed")]),
        ("request", "failed" if fail else "completed"),
    ]


def test_throttled_stream_has_one_technical_report_and_no_content(client, pilot):
    pilot.settings.candidate.profile.actions = ["chat"]
    pilot.settings.rate_limit.burst_limit = 1
    pilot.settings.rate_limit.requests_per_minute = 1
    first = client.post(CHATS).json()["id"]
    second = client.post(CHATS).json()["id"]
    headers = {"Accept": "application/x-ndjson", "X-ChatCV-Progress": "stages"}
    assert client.post(MESSAGES, json=question(first), headers=headers).is_success
    result = client.post(MESSAGES, json=question(second), headers=headers)
    assert result.status_code == 429
    assert result.headers["content-type"] == "application/json"
    assert client.get(f"{CHATS}/{second}").json()["turns"] == []
    completed, rejected = pilot.receiver.reports
    assert completed.selected
    assert rejected.request_id == result.headers["x-request-id"]
    assert rejected.outcome == "rejected"
    assert rejected.content is None
    assert not rejected.selected
