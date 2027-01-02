"""Conversation behavior through HTTP, without external models or private data."""

import asyncio
import json
import re
import socket
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
from typing import Any

import anyio.to_thread
import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient
from playwright.sync_api import Page, expect, sync_playwright
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from pytest import FixtureRequest, MonkeyPatch
from pytest_mock import MockerFixture

import main
from app.api import routes
from app.auth import auth
from app.config import AppConfig, DataPaths, EmbeddingConfig, LLMConfig
from app.modules import (
    conversations,
    guardrails,
    model_provider,
    rag_pipeline,
    summary_pipeline,
)
from app.utils import analytics


def respond_as_model(request: httpx.Request) -> httpx.Response:
    """Report topic markers in model input; do not emulate session management."""
    body = json.loads(request.content)
    if request.url.path == "/v1/embeddings":
        inputs = body["input"]
        if isinstance(inputs, str):
            inputs = [inputs]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": body["model"],
                "data": [
                    {"object": "embedding", "index": index, "embedding": [1.0, 0.0]}
                    for index in range(len(inputs))
                ],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )
    if request.url.path != "/v1/chat/completions":
        raise AssertionError(f"Unexpected model request: {request.url.path}")

    messages = body["messages"]
    if any(
        message["content"].startswith("Summarize candidate documents for")
        for message in messages
    ):
        answer = "Example Candidate develops Python software."
    elif not any(message["role"] == "system" for message in messages):
        # History-aware retrieval rewrites the query before the answer request.
        answer = "candidate professional skills"
    else:
        user_text = " ".join(
            message["content"] for message in messages if message["role"] == "user"
        )
        markers = [marker for marker in ("ALPHA", "BETA") if marker in user_text]
        answer = "Topics: " + ", ".join(markers)
    return httpx.Response(
        200,
        json={
            "id": "synthetic-completion",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
        },
    )


class ModelServer:
    """Control an external answer's timing without replacing application logic."""

    def __init__(self) -> None:
        self.pause_next_answer = False
        self.answer_inputs: list[list[dict[str, Any]]] = []
        self.fail_answers = False
        self.answer_override: str | None = None
        self.summary_inputs: list[list[dict[str, Any]]] = []
        self.fail_summaries = False
        self.started = Event()
        self.release = Event()

    @property
    def answer_requests(self) -> int:
        return len(self.answer_inputs)

    def respond(self, request: httpx.Request) -> httpx.Response:
        messages = (
            json.loads(request.content)["messages"]
            if request.url.path == "/v1/chat/completions"
            else []
        )
        is_summary = any(
            message["content"].startswith("Summarize candidate documents for")
            for message in messages
        )
        if is_summary:
            self.summary_inputs.append(messages)
            if self.fail_summaries:
                return httpx.Response(
                    400, json={"error": {"message": "Synthetic summary failure"}}
                )
        is_answer = any(message["role"] == "system" for message in messages)
        if is_answer:
            self.answer_inputs.append(messages)
            if self.fail_answers:
                return httpx.Response(
                    400, json={"error": {"message": "Synthetic model failure"}}
                )
        if self.pause_next_answer and (is_answer or is_summary):
            self.pause_next_answer = False
            self.started.set()
            if not self.release.wait(timeout=10):
                raise AssertionError("Test did not release the model response")
        response = respond_as_model(request)
        if is_answer and self.answer_override is not None:
            body = response.json()
            body["choices"][0]["message"]["content"] = self.answer_override
            return httpx.Response(200, json=body)
        return response


@pytest.fixture
def model_server() -> ModelServer:
    return ModelServer()


class Clock:
    """Advance only the application's elapsed-time source, without real sleeps."""

    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds

    def advance(self, seconds: float) -> None:
        self.seconds += seconds


@pytest.fixture
def clock(monkeypatch: MonkeyPatch) -> Clock:
    source = Clock()
    monkeypatch.setattr(conversations, "monotonic", source)
    monkeypatch.setattr(conversations, "time", source)
    return source


class PreparationGate:
    """Delay one incoming bootstrap request before the real app handles it."""

    def __init__(self) -> None:
        self.pause_next = False
        self.started = Event()
        self.release = Event()


@pytest.fixture
def preparation_gate() -> PreparationGate:
    return PreparationGate()


@pytest.fixture
def worker_gate(monkeypatch: MonkeyPatch) -> PreparationGate:
    """Pause external threadpool scheduling, not our generation/state logic."""
    gate = PreparationGate()
    original = anyio.to_thread.run_sync

    async def schedule(function: Any, *args: Any, **kwargs: Any) -> Any:
        target = getattr(function, "func", function)
        if gate.pause_next and getattr(target, "__name__", "") == "get_chat_completion":
            gate.pause_next = False
            gate.started.set()
            assert await asyncio.to_thread(
                gate.release.wait, 10
            ), "Worker was not released"
        return await original(function, *args, **kwargs)

    monkeypatch.setattr(anyio.to_thread, "run_sync", schedule)
    return gate


@pytest.fixture
def conversation_max_turns(request: FixtureRequest) -> int:
    return getattr(request, "param", 20)


@pytest.fixture
def conversation_capacity(request: FixtureRequest) -> int:
    return getattr(request, "param", 100)


@pytest.fixture
def conversation_database(request: FixtureRequest, tmp_path: Path) -> str:
    return (
        str(tmp_path / "synthetic.sqlite3") if getattr(request, "param", False) else ""
    )


@pytest.fixture
def visitors(
    conversation_database: str,
    monkeypatch: MonkeyPatch,
    mocker: MockerFixture,
    tmp_path: Path,
    model_server: ModelServer,
    preparation_gate: PreparationGate,
    conversation_max_turns: int,
    conversation_capacity: int,
) -> Iterator[tuple[TestClient, TestClient]]:
    """Keep real routing, RAG, document loading and a disposable Chroma index."""
    monkeypatch.setenv("INVITE_CODES", "{}")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(tmp_path / "resume.pdf")
    (tmp_path / "about.md").write_text("Example Candidate develops Python software.")
    settings = AppConfig(
        _env_file=None,
        LANGSMITH_API_KEY=None,
        OPENAI_API_KEY=None,
        LLM_API_KEY=None,
        EMBEDDING_API_KEY=None,
        conversation_db=conversation_database,
        conversation_max_turns=conversation_max_turns,
        conversation_capacity=conversation_capacity,
        llm=LLMConfig(
            provider="openai_compatible",
            model="synthetic-chat",
            base_url="http://model.test/v1",
        ),
        embedding=EmbeddingConfig(
            provider="openai_compatible",
            model="synthetic-embedding",
            base_url="http://model.test/v1",
        ),
        data=DataPaths(
            cv_path=str(tmp_path / "resume.pdf"),
            about_me_path=str(tmp_path / "about.md"),
            vector_db_path=str(tmp_path / "index"),
            analytics_log_path=str(tmp_path / "analytics.log"),
        ),
        chat_system_prompt="Answer about {candidate_name}. Context: {{context}}",
        summary_prompt_template="Summarize candidate documents for {candidate_name}: {{context}}",
    )
    # History/capacity tests intentionally generate many turns in one burst.
    settings.rate_limit.burst_limit = 200
    settings.candidate.name = "Example Candidate"
    monkeypatch.setattr(rag_pipeline, "config", settings)
    monkeypatch.setattr(summary_pipeline, "config", settings)
    monkeypatch.setattr(summary_pipeline.SummaryGenerator, "_instance", None)
    monkeypatch.setattr(analytics, "config", settings)
    monkeypatch.setattr(auth, "config", settings)
    monkeypatch.setattr(auth, "INVITE_CODES", {})
    monkeypatch.setattr(main, "config", settings)
    monkeypatch.setattr(routes, "config", settings)
    monkeypatch.setattr(conversations, "config", settings)
    monkeypatch.setattr(rag_pipeline.ChatRAGPipeline, "_instance", None)
    monkeypatch.setattr(routes, "advanced_analytics", analytics.AdvancedAnalytics())

    class ValidationAdapter:
        """No external Guardrails models; normal local input checks still run."""

        def validate(self, text: str) -> str:
            if "UNSAFE_SYNTHETIC_OUTPUT" in text:
                raise ValueError("Synthetic external content guard rejected output")
            return text

    monkeypatch.setattr(guardrails, "GUARDRAILS_AVAILABLE", False)
    monkeypatch.setattr(guardrails, "Guard", ValidationAdapter)
    chat_client = model_provider.ChatOpenAI
    embedding_client = model_provider.OpenAIEmbeddings
    with httpx.Client(transport=httpx.MockTransport(model_server.respond)) as client:
        mocker.patch.object(
            model_provider,
            "ChatOpenAI",
            side_effect=lambda **options: chat_client(http_client=client, **options),
        )
        mocker.patch.object(
            model_provider,
            "OpenAIEmbeddings",
            side_effect=lambda **options: embedding_client(
                http_client=client, **options
            ),
        )
        application = FastAPI()

        @application.middleware("http")
        async def delay_one_bootstrap(
            request: Request, call_next: Callable[[Request], Awaitable[Response]]
        ) -> Response:
            if (
                preparation_gate.pause_next
                and request.method == "POST"
                and request.url.path == "/chat/conversation"
            ):
                preparation_gate.pause_next = False
                preparation_gate.started.set()
                released = await asyncio.to_thread(preparation_gate.release.wait, 10)
                assert released, "Test did not release the bootstrap request"
            return await call_next(request)

        application.include_router(routes.router)
        application.add_api_route("/", main.index, response_class=HTMLResponse)
        with (
            TestClient(application, base_url="http://localhost") as visitor_a,
            TestClient(application, base_url="http://localhost") as visitor_b,
        ):
            yield visitor_a, visitor_b


@pytest.fixture
def browser_page(
    visitors: tuple[TestClient, TestClient],
    request: FixtureRequest,
    monkeypatch: MonkeyPatch,
) -> Iterator[Page]:
    """Serve the real page and API on an ephemeral local port for Chromium."""
    authenticated = getattr(request, "param", False)
    if authenticated:
        monkeypatch.setattr(
            auth,
            "INVITE_CODES",
            {"shared-code": {"active": True, "company": "Example Company"}},
        )
    ready = Event()

    class BrowserTestServer(uvicorn.Server):
        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            await super().startup(sockets=sockets)
            ready.set()

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = BrowserTestServer(
            uvicorn.Config(visitors[0].app, lifespan="off", log_level="warning")
        )
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            assert ready.wait(timeout=5), "Browser test server did not start"
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                try:
                    context = browser.new_context()
                    page = context.new_page()

                    page.context.route(
                        re.compile(r"^https?://(?!127\.0\.0\.1:)"),
                        lambda route: route.abort(),
                    )
                    page.clock.install()
                    page.goto(f"http://127.0.0.1:{port}/")
                    # External Tailwind is not needed to test behavior offline.
                    page.add_style_tag(content=".hidden { display: none !important; }")
                    if authenticated:
                        expect(page.locator("#login-modal")).to_be_visible()
                    else:
                        expect(page.locator("#login-modal")).to_be_hidden()
                    yield page
                finally:
                    browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive(), "Browser test server did not stop"


@pytest.mark.parametrize("fail_summary", [False, True])
def test_summary_uses_candidate_documents_without_changing_either_conversation(
    visitors: tuple[TestClient, TestClient],
    model_server: ModelServer,
    fail_summary: bool,
) -> None:
    visitor_a, visitor_b = visitors
    for visitor, topic in ((visitor_a, "ALPHA"), (visitor_b, "BETA")):
        assert (
            visitor.post(
                "/chat",
                json={"query": f"Please remember my professional topic {topic}."},
            ).status_code
            == 200
        )

    model_server.fail_summaries = fail_summary
    result = visitor_a.post("/summary")
    assert result.status_code == 200
    assert result.json()["skills"] == []
    if fail_summary:
        assert (
            result.json()["summary_md"]
            == "Unable to generate summary. Please try again."
        )
        assert "error" in result.json()
    else:
        assert (
            result.json()["summary_md"] == "Example Candidate develops Python software."
        )
        assert result.json()["style"] == "bullet"
    assert model_server.summary_inputs, "No real summary model request was made"
    for messages in model_server.summary_inputs:
        prompt = " ".join(message["content"] for message in messages)
        assert "Example Candidate develops Python software." in prompt
        assert "ALPHA" not in prompt
        assert "BETA" not in prompt

    for visitor, topic in ((visitor_a, "ALPHA"), (visitor_b, "BETA")):
        assert visitor.get("/chat/conversation").json() == {
            "messages": [
                {
                    "role": "user",
                    "content": f"Please remember my professional topic {topic}.",
                },
                {"role": "assistant", "content": f"Topics: {topic}"},
            ]
        }
        follow_up = visitor.post(
            "/chat", json={"query": "Which professional topic did I mention earlier?"}
        )
        assert follow_up.json()["answer"]["answer"] == f"Topics: {topic}"


@pytest.mark.browser
@pytest.mark.parametrize("browser_page", [True], indirect=True)
@pytest.mark.parametrize("transition", ["clear", "logout_login"])
def test_clear_during_bootstrap_does_not_submit_the_old_question(
    browser_page: Page, preparation_gate: PreparationGate, transition: str
) -> None:
    page = browser_page
    page.locator("#invite-code").fill("shared-code")
    page.locator("#login-form button").click()
    expect(page.locator("#login-modal")).to_be_hidden()
    page.locator("#chat-query").fill("Please remember my professional topic ALPHA.")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    page.clock.fast_forward(3001)
    preparation_gate.pause_next = True
    page.locator("#chat-query").fill("Please remember my professional topic BETA.")
    page.locator("#submit-btn").click()
    try:
        assert preparation_gate.started.wait(timeout=5)
        other = page.context.new_page()
        other.goto(page.url)
        other.add_style_tag(content=".hidden { display: none !important; }")
        expect(other.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
        if transition == "clear":
            other.locator("#clear-chat").click()
        else:
            other.locator("#logout-btn").click()
            expect(other.locator("#login-modal")).to_be_visible()
            other.locator("#invite-code").fill("shared-code")
            other.locator("#login-form button").click()
            expect(other.locator("#login-modal")).to_be_hidden()
        expect(other.locator("#response")).to_be_empty()
        expect(page.locator("#response")).to_be_empty()
        with page.expect_response(
            lambda response: response.request.method == "POST"
            and response.url.endswith("/chat/conversation")
        ):
            preparation_gate.release.set()
        fresh = "Which professional topic did I mention earlier?"
        page.clock.fast_forward(3001)
        page.locator("#chat-query").fill(fresh)
        page.locator("#submit-btn").click()
        expect(page.locator("#response > div")).to_have_text(
            [f"You: {fresh}", "Assistant: Topics: "]
        )
        assert page.context.request.get(
            f"{page.url.rstrip('/')}/chat/conversation"
        ).json() == {
            "messages": [
                {"role": "user", "content": fresh},
                {"role": "assistant", "content": "Topics: "},
            ]
        }
    finally:
        preparation_gate.release.set()


@pytest.mark.parametrize("transition", ["clear", "login", "logout"])
def test_reset_invalidates_chat_waiting_for_a_worker(
    visitors: tuple[TestClient, TestClient],
    worker_gate: PreparationGate,
    model_server: ModelServer,
    monkeypatch: MonkeyPatch,
    transition: str,
) -> None:
    visitor, _ = visitors
    monkeypatch.setattr(
        auth,
        "INVITE_CODES",
        {
            "shared-code": {"active": True, "company": "Example Company"},
            "other-code": {"active": True, "company": "Another Company"},
        },
    )
    assert (
        visitor.post("/auth/login", json={"invite_code": "shared-code"}).status_code
        == 200
    )
    assert (
        visitor.post(
            "/chat", json={"query": "Please remember my professional topic ALPHA."}
        ).status_code
        == 200
    )
    worker_gate.pause_next = True
    before = model_server.answer_requests
    with ThreadPoolExecutor(max_workers=1) as requests:
        pending = requests.submit(
            visitor.post,
            "/chat",
            json={"query": "Please remember my professional topic BETA."},
        )
        try:
            assert worker_gate.started.wait(timeout=5)
            if transition == "clear":
                assert visitor.delete("/chat/conversation").status_code == 204
            elif transition == "login":
                assert (
                    visitor.post(
                        "/auth/login", json={"invite_code": "other-code"}
                    ).status_code
                    == 200
                )
            else:
                assert visitor.post("/auth/logout").status_code == 200
        finally:
            worker_gate.release.set()
        rejected = pending.result(timeout=5)
    assert rejected.status_code == 409
    assert model_server.answer_requests == before
    if transition == "logout":
        assert (
            visitor.post("/auth/login", json={"invite_code": "shared-code"}).status_code
            == 200
        )
    assert visitor.get("/chat/conversation").json() == {"messages": []}
    fresh = visitor.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert fresh.status_code == 200
    assert fresh.json()["answer"]["answer"] == "Topics: "


def test_a_queued_generation_already_makes_its_conversation_busy(
    visitors: tuple[TestClient, TestClient], worker_gate: PreparationGate
) -> None:
    visitor_a, visitor_b = visitors
    assert visitor_a.post("/chat/conversation").status_code == 204
    worker_gate.pause_next = True
    with ThreadPoolExecutor(max_workers=1) as requests:
        pending = requests.submit(
            visitor_a.post,
            "/chat",
            json={"query": "Please remember my professional topic ALPHA."},
        )
        try:
            assert worker_gate.started.wait(timeout=5)
            refused = visitor_a.post(
                "/chat", json={"query": "Please remember my professional topic BETA."}
            )
            assert refused.status_code == 409
            assert refused.headers["X-Conversation-Status"] == "busy"
            assert (
                visitor_b.post(
                    "/chat", json={"query": "Describe the candidate."}
                ).status_code
                == 200
            )
        finally:
            worker_gate.release.set()
        assert pending.result(timeout=5).status_code == 200
    follow_up = visitor_a.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert follow_up.json()["answer"]["answer"] == "Topics: ALPHA"


def test_cancelling_a_request_before_worker_start_releases_its_reservation(
    visitors: tuple[TestClient, TestClient],
    worker_gate: PreparationGate,
    model_server: ModelServer,
) -> None:
    visitor, _ = visitors
    assert (
        visitor.post(
            "/chat", json={"query": "Please remember my professional topic ALPHA."}
        ).status_code
        == 200
    )
    before = model_server.answer_requests
    worker_gate.pause_next = True

    async def cancel_pending() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=visitor.app),
            base_url="http://localhost",
            cookies=visitor.cookies,
        ) as client:
            pending = asyncio.create_task(
                client.post(
                    "/chat",
                    json={"query": "Please remember my professional topic BETA."},
                )
            )
            try:
                assert await asyncio.to_thread(worker_gate.started.wait, 5)
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            finally:
                worker_gate.release.set()

    asyncio.run(cancel_pending())
    assert model_server.answer_requests == before
    follow_up = visitor.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert follow_up.status_code == 200
    assert follow_up.json()["answer"]["answer"] == "Topics: ALPHA"


@pytest.mark.parametrize("conversation_database", [False, True], indirect=True)
def test_anonymous_visitors_keep_independent_follow_up_context(
    visitors: tuple[TestClient, TestClient],
) -> None:
    visitor_a, visitor_b = visitors
    answers = []
    for visitor, question in (
        (visitor_a, "Please remember my professional topic ALPHA."),
        (visitor_b, "Please remember my professional topic BETA."),
        (visitor_a, "Which professional topic did I mention earlier?"),
        (visitor_b, "Which professional topic did I mention earlier?"),
    ):
        response = visitor.post("/chat", json={"query": question})
        assert response.status_code == 200
        data: dict[str, Any] = response.json()
        answers.append(data["answer"]["answer"])

    assert answers == ["Topics: ALPHA", "Topics: BETA", "Topics: ALPHA", "Topics: BETA"]


@pytest.mark.parametrize(
    "failure", ["invalid_input", "provider", "rejected_output", "empty_output"]
)
@pytest.mark.parametrize("conversation_database", [False, True], indirect=True)
def test_failed_turns_preserve_successful_context_and_allow_a_follow_up(
    visitors: tuple[TestClient, TestClient], model_server: ModelServer, failure: str
) -> None:
    visitor_a, visitor_b = visitors
    for visitor, topic in ((visitor_a, "ALPHA"), (visitor_b, "BETA")):
        assert (
            visitor.post(
                "/chat",
                json={"query": f"Please remember my professional topic {topic}."},
            ).status_code
            == 200
        )
    model_server.fail_answers = failure == "provider"
    if failure == "rejected_output":
        model_server.answer_override = "UNSAFE_SYNTHETIC_OUTPUT"
    elif failure == "empty_output":
        model_server.answer_override = "   "
    question = (
        "Discuss topic BETA and the weather."
        if failure == "invalid_input"
        else "Please remember my professional topic BETA."
    )
    failed = visitor_a.post("/chat", json={"query": question})
    assert failed.status_code == 200  # Preserve the existing error response shape.
    model_server.fail_answers = False
    model_server.answer_override = None

    for visitor, topic in ((visitor_a, "ALPHA"), (visitor_b, "BETA")):
        assert visitor.get("/chat/conversation").json() == {
            "messages": [
                {
                    "role": "user",
                    "content": f"Please remember my professional topic {topic}.",
                },
                {"role": "assistant", "content": f"Topics: {topic}"},
            ]
        }
        follow_up = visitor.post(
            "/chat", json={"query": "Which professional topic did I mention earlier?"}
        )
        assert follow_up.status_code == 200
        assert follow_up.json()["answer"]["answer"] == f"Topics: {topic}"


@pytest.mark.parametrize("configured_limit", [None, 2])
def test_only_latest_completed_turns_remain_in_transcript_and_model_context(
    visitors: tuple[TestClient, TestClient],
    monkeypatch: MonkeyPatch,
    configured_limit: int | None,
) -> None:
    visitor, _ = visitors
    if configured_limit is not None:
        monkeypatch.setattr(main.config, "conversation_max_turns", configured_limit)
    limit = configured_limit if configured_limit is not None else 20
    assert (
        visitor.post(
            "/chat", json={"query": "Please remember my professional topic ALPHA."}
        ).status_code
        == 200
    )
    for index in range(limit):
        assert (
            visitor.post(
                "/chat",
                json={"query": f"Describe the candidate's skills, request {index}."},
            ).status_code
            == 200
        )

    follow_up = "Which professional topic did I mention earlier?"
    response = visitor.post("/chat", json={"query": follow_up})
    assert response.status_code == 200
    assert response.json()["answer"]["answer"] == "Topics: "
    transcript = visitor.get("/chat/conversation").json()["messages"]
    assert len(transcript) == 2 * limit
    assert transcript[0]["content"] == "Describe the candidate's skills, request 1."
    assert transcript[-2:] == [
        {"role": "user", "content": follow_up},
        {"role": "assistant", "content": "Topics: "},
    ]


@pytest.mark.parametrize("configured_minutes", [None, 1])
@pytest.mark.parametrize("submission_path", ["/chat", "/chat/conversation"])
def test_idle_context_expires_despite_passive_reads_and_requires_resubmission(
    visitors: tuple[TestClient, TestClient],
    clock: Clock,
    model_server: ModelServer,
    monkeypatch: MonkeyPatch,
    configured_minutes: int | None,
    submission_path: str,
) -> None:
    visitor_a, visitor_b = visitors
    if configured_minutes is not None:
        monkeypatch.setattr(
            main.config, "conversation_idle_minutes", configured_minutes
        )
    idle_seconds = 60 * (configured_minutes if configured_minutes is not None else 30)
    assert (
        visitor_a.post(
            "/chat", json={"query": "Please remember my professional topic ALPHA."}
        ).status_code
        == 200
    )
    clock.advance(idle_seconds / 2)
    assert len(visitor_a.get("/chat/conversation").json()["messages"]) == 2
    assert visitor_a.post("/chat/conversation").status_code == 204
    assert (
        visitor_b.post(
            "/chat", json={"query": "Please remember my professional topic BETA."}
        ).status_code
        == 200
    )
    clock.advance(idle_seconds / 2)

    expired = visitor_a.get("/chat/conversation")
    assert expired.status_code == 200
    assert expired.json() == {"messages": []}
    assert expired.headers["X-Conversation-Status"] == "expired"
    before = model_server.answer_requests
    rejected = visitor_a.post(
        submission_path,
        json={"query": "Which professional topic did I mention earlier?"},
    )
    assert rejected.status_code == 409
    assert rejected.headers["X-Conversation-Status"] == "expired"
    assert model_server.answer_requests == before
    assert visitor_a.get("/chat/conversation").json() == {"messages": []}

    for visitor, expected in ((visitor_a, "Topics: "), (visitor_b, "Topics: BETA")):
        retry = visitor.post(
            "/chat", json={"query": "Which professional topic did I mention earlier?"}
        )
        assert retry.status_code == 200
        assert retry.json()["answer"]["answer"] == expected


@pytest.mark.parametrize("configured_limit", [None, 2])
@pytest.mark.parametrize("submission_path", ["/chat", "/chat/conversation"])
def test_capacity_rejects_new_visitors_without_evicting_active_context(
    visitors: tuple[TestClient, TestClient],
    monkeypatch: MonkeyPatch,
    model_server: ModelServer,
    configured_limit: int | None,
    submission_path: str,
) -> None:
    visitor_a, newcomer = visitors
    if configured_limit is not None:
        monkeypatch.setattr(main.config, "conversation_capacity", configured_limit)
    limit = configured_limit if configured_limit is not None else 100
    assert (
        visitor_a.post(
            "/chat", json={"query": "Please remember my professional topic ALPHA."}
        ).status_code
        == 200
    )
    for _ in range(limit - 1):
        with TestClient(visitor_a.app, base_url="http://localhost") as other:
            assert other.post("/chat/conversation").status_code == 204

    before = model_server.answer_requests
    refused = newcomer.post(submission_path, json={"query": "Describe the candidate."})
    assert refused.status_code == 503
    assert refused.headers["X-Conversation-Status"] == "capacity"
    assert model_server.answer_requests == before
    assert "visitor_session" not in newcomer.cookies
    follow_up = visitor_a.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert follow_up.status_code == 200
    assert follow_up.json()["answer"]["answer"] == "Topics: ALPHA"


def test_capacity_reclaims_expired_context_but_keeps_active_visitors(
    visitors: tuple[TestClient, TestClient], clock: Clock, monkeypatch: MonkeyPatch
) -> None:
    abandoned, newcomer = visitors
    monkeypatch.setattr(main.config, "conversation_capacity", 2)
    assert (
        abandoned.post(
            "/chat", json={"query": "Please remember my professional topic ALPHA."}
        ).status_code
        == 200
    )
    clock.advance(900)
    with TestClient(abandoned.app, base_url="http://localhost") as active:
        assert (
            active.post(
                "/chat", json={"query": "Please remember my professional topic BETA."}
            ).status_code
            == 200
        )
        clock.advance(900)
        admitted = newcomer.post("/chat", json={"query": "Describe the candidate."})
        assert admitted.status_code == 200
        assert admitted.json()["answer"]["answer"] == "Topics: "
        retained = active.post(
            "/chat", json={"query": "Which professional topic did I mention earlier?"}
        )
        assert retained.json()["answer"]["answer"] == "Topics: BETA"

    expired = abandoned.get("/chat/conversation")
    assert expired.json() == {"messages": []}
    assert expired.headers["X-Conversation-Status"] == "expired"
    rejected = abandoned.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert rejected.status_code == 409
    assert rejected.headers["X-Conversation-Status"] == "expired"
    # Forget the reclaimed identity without retaining an unbounded tombstone map.
    assert "visitor_session" not in abandoned.cookies
    assert abandoned.post("/chat/conversation").status_code == 503
    clock.advance(1800)
    fresh = abandoned.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert fresh.status_code == 200
    assert fresh.json()["answer"]["answer"] == "Topics: "


def test_reclaiming_a_slot_invalidates_its_still_running_generation(
    visitors: tuple[TestClient, TestClient],
    clock: Clock,
    monkeypatch: MonkeyPatch,
    model_server: ModelServer,
) -> None:
    old_visitor, newcomer = visitors
    monkeypatch.setattr(main.config, "conversation_capacity", 1)
    assert (
        old_visitor.post(
            "/chat", json={"query": "Please remember my professional topic ALPHA."}
        ).status_code
        == 200
    )
    model_server.pause_next_answer = True
    with ThreadPoolExecutor(max_workers=1) as requests:
        pending = requests.submit(
            old_visitor.post,
            "/chat",
            json={"query": "Please remember my professional topic BETA."},
        )
        try:
            assert model_server.started.wait(timeout=5), "Model request never started"
            clock.advance(1800)
            admitted = newcomer.post("/chat", json={"query": "Describe the candidate."})
            assert admitted.status_code == 200
        finally:
            model_server.release.set()
        stale = pending.result(timeout=5)

    assert stale.status_code == 409
    assert stale.headers["X-Conversation-Status"] == "expired"
    assert old_visitor.get("/chat/conversation").json() == {"messages": []}
    retained = newcomer.get("/chat/conversation").json()["messages"]
    assert retained == [
        {"role": "user", "content": "Describe the candidate."},
        {"role": "assistant", "content": "Topics: "},
    ]


@pytest.mark.parametrize("reset_action", ["clear", "login", "logout"])
def test_explicit_reset_forgets_a_reclaimed_visitor_identity(
    visitors: tuple[TestClient, TestClient],
    clock: Clock,
    monkeypatch: MonkeyPatch,
    reset_action: str,
) -> None:
    old_visitor, newcomer = visitors
    monkeypatch.setattr(main.config, "conversation_capacity", 1)
    assert old_visitor.post("/chat/conversation").status_code == 204
    clock.advance(1800)
    assert newcomer.post("/chat/conversation").status_code == 204
    if reset_action == "login":
        monkeypatch.setattr(
            auth,
            "INVITE_CODES",
            {"shared-code": {"active": True, "company": "Example Company"}},
        )
        reset = old_visitor.post("/auth/login", json={"invite_code": "shared-code"})
    elif reset_action == "logout":
        reset = old_visitor.post("/auth/logout")
    else:
        reset = old_visitor.delete("/chat/conversation")
    assert reset.status_code in (200, 204)
    assert "visitor_session" not in old_visitor.cookies
    # An explicit reset already acknowledges the old context's removal.
    assert old_visitor.post("/chat/conversation").status_code == 503


@pytest.mark.parametrize("conversation_database", [False, True], indirect=True)
def test_expiration_discards_a_generation_that_finishes_after_the_idle_deadline(
    visitors: tuple[TestClient, TestClient], clock: Clock, model_server: ModelServer
) -> None:
    visitor, _ = visitors
    assert (
        visitor.post(
            "/chat", json={"query": "Please remember my professional topic ALPHA."}
        ).status_code
        == 200
    )
    model_server.pause_next_answer = True
    with ThreadPoolExecutor(max_workers=1) as requests:
        pending = requests.submit(
            visitor.post,
            "/chat",
            json={"query": "Please remember my professional topic BETA."},
        )
        try:
            assert model_server.started.wait(timeout=5), "Model request never started"
            clock.advance(1800)
        finally:
            model_server.release.set()
        stale = pending.result(timeout=5)

    assert stale.status_code == 409
    assert stale.headers["X-Conversation-Status"] == "expired"
    assert visitor.get("/chat/conversation").json() == {"messages": []}
    retry = visitor.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert retry.status_code == 200
    assert retry.json()["answer"]["answer"] == "Topics: "


@pytest.mark.parametrize("authenticated", [False, True])
def test_visitors_can_read_only_their_current_transcript(
    visitors: tuple[TestClient, TestClient],
    monkeypatch: MonkeyPatch,
    authenticated: bool,
) -> None:
    visitor_a, visitor_b = visitors
    if authenticated:
        monkeypatch.setattr(
            auth,
            "INVITE_CODES",
            {"shared-code": {"active": True, "company": "Example Company"}},
        )
    for visitor, topic in ((visitor_a, "ALPHA"), (visitor_b, "BETA")):
        if authenticated:
            assert (
                visitor.post(
                    "/auth/login", json={"invite_code": "shared-code"}
                ).status_code
                == 200
            )
        question = f"Please remember my professional topic {topic}."
        sent = visitor.post("/chat", json={"query": question})
        assert sent.status_code == 200
        transcript = visitor.get("/chat/conversation")
        assert transcript.status_code == 200
        assert transcript.headers["cache-control"] == "no-store"
        assert transcript.json() == {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": f"Topics: {topic}"},
            ]
        }

    cleared = visitor_a.delete("/chat/conversation")
    assert cleared.status_code == 204
    assert visitor_a.get("/chat/conversation").json() == {"messages": []}
    assert visitor_b.get("/chat/conversation").json() == {
        "messages": [
            {"role": "user", "content": "Please remember my professional topic BETA."},
            {"role": "assistant", "content": "Topics: BETA"},
        ]
    }
    if authenticated:
        assert visitor_a.post("/auth/logout").status_code == 200
        assert visitor_a.get("/chat/conversation").status_code == 401


def test_clear_resets_only_the_current_visitors_context(
    visitors: tuple[TestClient, TestClient],
) -> None:
    visitor_a, visitor_b = visitors
    for visitor, topic in ((visitor_a, "ALPHA"), (visitor_b, "BETA")):
        response = visitor.post(
            "/chat", json={"query": f"Please remember my professional topic {topic}."}
        )
        assert response.status_code == 200

    cleared = visitor_a.delete("/chat/conversation")
    assert cleared.status_code == 204

    answers = []
    for visitor in (visitor_a, visitor_b):
        response = visitor.post(
            "/chat", json={"query": "Which professional topic did I mention earlier?"}
        )
        assert response.status_code == 200
        answers.append(response.json()["answer"]["answer"])

    assert answers == ["Topics: ", "Topics: BETA"]


@pytest.mark.parametrize(
    ("login_code", "expected_status", "expected_topic"),
    [
        ("shared-code", 200, "Topics: "),
        ("different-code", 200, "Topics: "),
        ("invalid-code", 401, "Topics: ALPHA"),
    ],
)
def test_only_successful_login_resets_the_visitors_conversation(
    visitors: tuple[TestClient, TestClient],
    monkeypatch: MonkeyPatch,
    login_code: str,
    expected_status: int,
    expected_topic: str,
) -> None:
    visitor_a, visitor_b = visitors
    monkeypatch.setattr(
        auth,
        "INVITE_CODES",
        {
            "shared-code": {"active": True, "company": "Example Company"},
            "different-code": {"active": True, "company": "Other Company"},
        },
    )
    for visitor, topic in ((visitor_a, "ALPHA"), (visitor_b, "BETA")):
        login = visitor.post("/auth/login", json={"invite_code": "shared-code"})
        assert login.status_code == 200
        seeded = visitor.post(
            "/chat", json={"query": f"Please remember my professional topic {topic}."}
        )
        assert seeded.status_code == 200
        assert seeded.json()["answer"]["answer"] == f"Topics: {topic}"

    changed = visitor_a.post("/auth/login", json={"invite_code": login_code})
    assert changed.status_code == expected_status

    answers = []
    for visitor in (visitor_a, visitor_b):
        response = visitor.post(
            "/chat", json={"query": "Which professional topic did I mention earlier?"}
        )
        assert response.status_code == 200
        answers.append(response.json()["answer"]["answer"])

    assert answers == [expected_topic, "Topics: BETA"]


@pytest.mark.parametrize("authenticated", [False, True])
@pytest.mark.parametrize("conversation_database", [False, True], indirect=True)
def test_logout_resets_only_the_visitors_context_and_discards_a_pending_answer(
    visitors: tuple[TestClient, TestClient],
    model_server: ModelServer,
    monkeypatch: MonkeyPatch,
    authenticated: bool,
) -> None:
    visitor_a, visitor_b = visitors
    if authenticated:
        monkeypatch.setattr(
            auth,
            "INVITE_CODES",
            {"shared-code": {"active": True, "company": "Example Company"}},
        )
    for visitor, topic in ((visitor_a, "ALPHA"), (visitor_b, "BETA")):
        if authenticated:
            login = visitor.post("/auth/login", json={"invite_code": "shared-code"})
            assert login.status_code == 200
        seeded = visitor.post(
            "/chat", json={"query": f"Please remember my professional topic {topic}."}
        )
        assert seeded.status_code == 200
        assert seeded.json()["answer"]["answer"] == f"Topics: {topic}"

    model_server.pause_next_answer = True
    with ThreadPoolExecutor(max_workers=2) as requests:
        pending = requests.submit(
            visitor_a.post,
            "/chat",
            json={"query": "Which professional topic did I mention earlier?"},
        )
        try:
            assert model_server.started.wait(timeout=5), "Model request never started"
            logout = requests.submit(visitor_a.post, "/auth/logout")
            assert logout.result(timeout=2).status_code == 200
        finally:
            model_server.release.set()
        stale = pending.result(timeout=5)

    assert stale.status_code == 409
    own_follow_up = visitor_a.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    if authenticated:
        assert own_follow_up.status_code == 401
        status = visitor_a.get("/auth/status")
        assert status.json()["authenticated"] is False
    else:
        assert own_follow_up.status_code == 200
        assert own_follow_up.json()["answer"]["answer"] == "Topics: "

    other_follow_up = visitor_b.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert other_follow_up.status_code == 200
    assert other_follow_up.json()["answer"]["answer"] == "Topics: BETA"


@pytest.mark.parametrize("conversation_database", [False, True], indirect=True)
def test_busy_conversation_rejects_a_second_request_but_not_another_visitor(
    visitors: tuple[TestClient, TestClient], model_server: ModelServer
) -> None:
    visitor_a, visitor_b = visitors
    initial = visitor_a.post(
        "/chat", json={"query": "Please remember my professional topic ALPHA."}
    )
    assert initial.status_code == 200
    model_server.pause_next_answer = True
    with ThreadPoolExecutor(max_workers=2) as requests:
        pending = requests.submit(
            visitor_a.post,
            "/chat",
            json={"query": "Which professional topic did I mention earlier?"},
        )
        try:
            assert model_server.started.wait(timeout=5), "Model request never started"
            busy = requests.submit(
                visitor_a.post,
                "/chat",
                json={"query": "Please remember my professional topic BETA."},
            ).result(timeout=2)
            assert busy.status_code == 409
            assert busy.json() == {
                "detail": "Conversation is busy. Please wait for the current answer."
            }
            other = requests.submit(
                visitor_b.post,
                "/chat",
                json={"query": "Please remember my professional topic BETA."},
            ).result(timeout=2)
            assert other.status_code == 200
            assert other.json()["answer"]["answer"] == "Topics: BETA"
        finally:
            model_server.release.set()
        assert pending.result(timeout=5).status_code == 200

    recovered = visitor_a.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert recovered.status_code == 200
    assert recovered.json()["answer"]["answer"] == "Topics: ALPHA"


def test_clear_discards_an_in_flight_answer(
    visitors: tuple[TestClient, TestClient], model_server: ModelServer
) -> None:
    visitor, _ = visitors
    # Establish ownership before starting a second request from the same browser.
    initial = visitor.post("/chat", json={"query": "What are the candidate's skills?"})
    assert initial.status_code == 200
    model_server.pause_next_answer = True

    with ThreadPoolExecutor(max_workers=2) as requests:
        pending = requests.submit(
            visitor.post,
            "/chat",
            json={"query": "Please remember my professional topic ALPHA."},
        )
        try:
            assert model_server.started.wait(timeout=5), "Model request never started"
            cleared = requests.submit(visitor.delete, "/chat/conversation")
            assert cleared.result(timeout=2).status_code == 204
        finally:
            model_server.release.set()

        stale = pending.result(timeout=5)

    assert stale.status_code == 409
    assert stale.json() == {"detail": "Conversation was reset; answer discarded."}
    follow_up = visitor.post(
        "/chat", json={"query": "Which professional topic did I mention earlier?"}
    )
    assert follow_up.status_code == 200
    assert follow_up.json()["answer"]["answer"] == "Topics: "


@pytest.mark.browser
@pytest.mark.parametrize("fail_summary", [False, True])
def test_summary_button_keeps_its_result_separate_from_chat_and_draft(
    browser_page: Page, model_server: ModelServer, fail_summary: bool
) -> None:
    page = browser_page
    query = page.locator("#chat-query")
    query.fill("Please remember my professional topic ALPHA.")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    transcript = [
        "You: Please remember my professional topic ALPHA.",
        "Assistant: Topics: ALPHA",
    ]
    draft = "An unsent question about the candidate's skills."
    query.fill(draft)
    model_server.fail_summaries = fail_summary
    page.locator("#summary-button").click()
    expected = (
        "Unable to generate summary. Please try again."
        if fail_summary
        else "Example Candidate develops Python software."
    )
    expect(page.locator("#summary-response")).to_contain_text(expected)
    expect(page.locator("#response > div")).to_have_text(transcript)
    expect(query).to_have_value(draft)
    page.reload()
    page.add_style_tag(content=".hidden { display: none !important; }")
    expect(page.locator("#response > div")).to_have_text(transcript)
    query.fill("Which professional topic did I mention earlier?")
    page.locator("#submit-btn").click()
    expect(page.locator("#response > div")).to_have_count(4)
    expect(page.locator("#response > div").last).to_have_text(
        "Assistant: Topics: ALPHA"
    )


@pytest.mark.browser
def test_local_input_validation_does_not_add_an_assistant_turn(
    browser_page: Page, model_server: ModelServer
) -> None:
    page = browser_page
    page.locator("#chat-query").fill("Please remember my professional topic ALPHA.")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    before = model_server.answer_requests
    page.locator("#chat-query").fill("   ")
    page.locator("#submit-btn").click()
    expect(page.locator("#chat-status")).to_have_text("Query cannot be empty")
    expect(page.locator("#response > div")).to_have_text(
        [
            "You: Please remember my professional topic ALPHA.",
            "Assistant: Topics: ALPHA",
        ]
    )
    expect(page.locator("#chat-query")).to_have_value("   ")
    assert model_server.answer_requests == before


@pytest.mark.browser
@pytest.mark.parametrize("failure", ["provider", "rejected_output", "transport"])
def test_failed_generation_is_a_notice_not_a_visible_or_stored_turn(
    browser_page: Page, model_server: ModelServer, failure: str
) -> None:
    page = browser_page
    query = page.locator("#chat-query")
    query.fill("Please remember my professional topic ALPHA.")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    transcript = [
        "You: Please remember my professional topic ALPHA.",
        "Assistant: Topics: ALPHA",
    ]
    model_server.fail_answers = failure == "provider"
    if failure == "rejected_output":
        model_server.answer_override = "UNSAFE_SYNTHETIC_OUTPUT"
    if failure == "transport":
        page.route("**/chat", lambda route: route.abort(), times=1)
    page.clock.fast_forward(3001)
    draft = "Please remember my professional topic BETA."
    query.fill(draft)
    page.locator("#submit-btn").click()
    expected_notice = (
        "An error occurred. Please try again."
        if failure == "transport"
        else "I'm sorry, but I cannot provide a response to that query."
    )
    expect(page.locator("#chat-status")).to_have_text(expected_notice)
    expect(page.locator("#response > div")).to_have_text(transcript)
    expect(query).to_have_value(draft)
    expect(page.locator("#submit-btn")).to_be_enabled()
    model_server.fail_answers = False
    model_server.answer_override = None
    page.reload()
    page.add_style_tag(content=".hidden { display: none !important; }")
    expect(page.locator("#response > div")).to_have_text(transcript)
    query.fill("Which professional topic did I mention earlier?")
    page.locator("#submit-btn").click()
    expect(page.locator("#response > div")).to_have_count(4)
    expect(page.locator("#response > div").last).to_have_text(
        "Assistant: Topics: ALPHA"
    )


@pytest.mark.browser
@pytest.mark.parametrize("conversation_capacity", [2], indirect=True)
def test_capacity_notice_preserves_the_draft_until_a_slot_is_available(
    browser_page: Page,
    visitors: tuple[TestClient, TestClient],
    clock: Clock,
    model_server: ModelServer,
) -> None:
    for visitor in visitors:
        assert visitor.post("/chat/conversation").status_code == 204
    page = browser_page
    draft = "What are the candidate's professional skills?"
    page.locator("#chat-query").fill(draft)
    before = model_server.answer_requests
    page.locator("#submit-btn").click()
    expect(page.locator("#chat-status")).to_have_text(
        "Conversation capacity is temporarily full. Please try again later."
    )
    expect(page.locator("#response")).to_be_empty()
    expect(page.locator("#chat-query")).to_have_value(draft)
    expect(page.locator("#submit-btn")).to_be_enabled()
    assert model_server.answer_requests == before

    clock.advance(1800)
    page.clock.fast_forward(3001)
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics:")
    expect(page.locator("#chat-query")).to_have_value("")


@pytest.mark.browser
@pytest.mark.parametrize("reload_before_submission", [False, True])
def test_expired_submission_preserves_draft_and_requires_explicit_retry(
    browser_page: Page,
    clock: Clock,
    model_server: ModelServer,
    reload_before_submission: bool,
) -> None:
    page = browser_page
    query = page.locator("#chat-query")
    query.fill("Please remember my professional topic ALPHA.")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    other_tab = page.context.new_page()
    other_tab.goto(page.url)
    other_tab.add_style_tag(content=".hidden { display: none !important; }")
    expect(other_tab.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    other_tab.locator("#chat-query").fill("A separate unsent draft.")
    clock.advance(1800)
    if reload_before_submission:
        page.reload()
        page.add_style_tag(content=".hidden { display: none !important; }")
        expect(page.locator("#chat-status")).to_have_text(
            "Conversation expired after inactivity. Review and resubmit your question."
        )
    page.clock.fast_forward(3001)
    draft = "Which professional topic did I mention earlier?"
    query.fill(draft)
    before = model_server.answer_requests
    page.locator("#submit-btn").click()
    expect(page.locator("#chat-status")).to_have_text(
        "Conversation expired after inactivity. Review and resubmit your question."
    )
    expect(page.locator("#response")).to_be_empty()
    expect(query).to_have_value(draft)
    expect(page.locator("#submit-btn")).to_be_enabled()
    expect(other_tab.locator("#response")).to_be_empty()
    expect(other_tab.locator("#chat-status")).to_have_text(
        "Conversation expired after inactivity. Review and resubmit your question."
    )
    expect(other_tab.locator("#chat-query")).to_have_value("A separate unsent draft.")
    assert model_server.answer_requests == before

    page.clock.fast_forward(3001)
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics:")
    expect(page.locator("#response")).not_to_contain_text("ALPHA")
    expect(query).to_have_value("")


@pytest.mark.browser
@pytest.mark.parametrize("conversation_max_turns", [2], indirect=True)
def test_browser_shows_only_the_configured_context_window(
    browser_page: Page,
) -> None:
    page = browser_page
    expect(
        page.get_by_text(
            "Only the latest 2 completed question/answer pairs are remembered and displayed."
        )
    ).to_be_visible()
    questions = [
        "Please remember my professional topic ALPHA.",
        "Describe the candidate's skills, request 0.",
        "Describe the candidate's skills, request 1.",
        "Which professional topic did I mention earlier?",
    ]
    for question in questions:
        page.locator("#chat-query").fill(question)
        page.locator("#submit-btn").click()
        expect(page.locator("#submit-btn")).to_be_enabled()
        page.clock.fast_forward(3001)

    transcript = page.locator("#response")
    expect(transcript.locator(":scope > div")).to_have_count(4)
    expect(transcript).not_to_contain_text(questions[0])
    expect(transcript).not_to_contain_text(questions[1])
    expect(transcript.locator(":scope > div").last).to_have_text("Assistant: Topics: ")
    page.reload()
    expect(transcript.locator(":scope > div")).to_have_count(4)
    expect(transcript).to_contain_text(questions[-1])


@pytest.mark.browser
@pytest.mark.parametrize("first_query", [True, False])
def test_clear_button_resets_context_and_hides_a_late_answer(
    browser_page: Page, model_server: ModelServer, first_query: bool
) -> None:
    page = browser_page
    query = page.locator("#chat-query")
    if not first_query:
        query.fill("What are the candidate's skills?")
        page.locator("#submit-btn").click()
        expect(page.locator("#response")).to_contain_text("Topics:")
        page.clock.fast_forward(3001)
    model_server.pause_next_answer = True
    query.fill("Please remember my professional topic ALPHA.")
    with page.expect_request(
        lambda request: request.method == "POST" and request.url.endswith("/chat")
    ):
        page.locator("#submit-btn").click()

    try:
        assert model_server.started.wait(timeout=5), "Model request never started"
        with page.expect_response(
            lambda response: response.request.method == "DELETE"
            and response.url.endswith("/chat/conversation"),
            timeout=3000,
        ) as reset:
            page.locator("#clear-chat").click()
        assert reset.value.status == 204
        expect(page.locator("#response")).to_be_empty()
        with page.expect_response(
            lambda response: response.request.method == "POST"
            and response.url.endswith("/chat"),
        ) as pending:
            model_server.release.set()
        assert pending.value.status == 409
        expect(page.locator("#submit-btn")).to_be_enabled()
        expect(page.locator("#response")).to_be_empty()
    finally:
        model_server.release.set()

    page.clock.fast_forward(3001)
    query.fill("Which professional topic did I mention earlier?")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics:")
    expect(page.locator("#response")).not_to_contain_text("ALPHA")


@pytest.mark.browser
def test_failed_clear_keeps_the_visible_and_server_context(browser_page: Page) -> None:
    page = browser_page
    query = page.locator("#chat-query")
    query.fill("Please remember my professional topic ALPHA.")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    transcript = page.locator("#response").inner_text()

    # Simulate a dropped reset request, not a replacement backend implementation.
    page.route(
        "**/chat/conversation",
        lambda route: (
            route.abort() if route.request.method == "DELETE" else route.continue_()
        ),
    )
    page.locator("#clear-chat").click()
    expect(page.locator("#chat-status")).to_have_text(
        "Could not clear the conversation. Please try again."
    )
    expect(page.locator("#response")).to_have_text(transcript, use_inner_text=True)
    expect(page.locator("#clear-chat")).to_be_enabled()
    expect(page.locator("#submit-btn")).to_be_enabled()

    page.clock.fast_forward(3001)
    query.fill("Which professional topic did I mention earlier?")
    page.locator("#submit-btn").click()
    expect(page.locator("#response > div")).to_have_count(4)
    expect(page.locator("#response > div").last).to_have_text(
        "Assistant: Topics: ALPHA"
    )


@pytest.mark.browser
@pytest.mark.parametrize("browser_page", [True], indirect=True)
def test_logout_hides_the_transcript_and_late_answer_before_logging_in_again(
    browser_page: Page, model_server: ModelServer
) -> None:
    page = browser_page
    page.locator("#invite-code").fill("shared-code")
    page.locator("#login-form button").click()
    expect(page.locator("#login-modal")).to_be_hidden()
    query = page.locator("#chat-query")
    query.fill("Please remember my professional topic ALPHA.")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")

    page.clock.fast_forward(3001)
    model_server.pause_next_answer = True
    query.fill("Which professional topic did I mention earlier?")
    with page.expect_request(
        lambda request: request.method == "POST" and request.url.endswith("/chat")
    ):
        page.locator("#submit-btn").click()
    try:
        assert model_server.started.wait(timeout=5), "Model request never started"
        with page.expect_response("**/auth/logout") as logged_out:
            page.locator("#logout-btn").click()
        assert logged_out.value.status == 200
        expect(page.locator("#login-modal")).to_be_visible()
        expect(page.locator("#response")).to_be_empty()
        with page.expect_response("**/chat") as pending:
            model_server.release.set()
        assert pending.value.status == 409
        expect(page.locator("#response")).to_be_empty()
        expect(page.locator("#submit-btn")).to_be_enabled()
    finally:
        model_server.release.set()

    page.locator("#invite-code").fill("shared-code")
    page.locator("#login-form button").click()
    expect(page.locator("#login-modal")).to_be_hidden()
    page.clock.fast_forward(3001)
    query.fill("Which professional topic did I mention earlier?")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics:")
    expect(page.locator("#response > div")).to_have_count(2)
    expect(page.locator("#response")).not_to_contain_text("ALPHA")


@pytest.mark.browser
@pytest.mark.parametrize("browser_page", [True], indirect=True)
@pytest.mark.parametrize("failure", ["http", "network"])
def test_failed_logout_keeps_the_authenticated_conversation(
    browser_page: Page, failure: str
) -> None:
    page = browser_page
    page.locator("#invite-code").fill("shared-code")
    page.locator("#login-form button").click()
    expect(page.locator("#login-modal")).to_be_hidden()
    query = page.locator("#chat-query")
    query.fill("Please remember my professional topic ALPHA.")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    transcript = page.locator("#response").inner_text()

    page.route(
        "**/auth/logout",
        lambda route: (
            route.abort()
            if failure == "network"
            else route.fulfill(status=503, json={"detail": "Temporarily unavailable"})
        ),
    )
    page.locator("#logout-btn").click()
    expect(page.locator("#chat-status")).to_have_text(
        "Could not log out. Please try again."
    )
    expect(page.locator("#login-modal")).to_be_hidden()
    expect(page.locator("#user-info")).to_be_visible()
    expect(page.locator("#response")).to_have_text(transcript, use_inner_text=True)

    page.clock.fast_forward(3001)
    query.fill("Which professional topic did I mention earlier?")
    page.locator("#submit-btn").click()
    expect(page.locator("#response > div")).to_have_count(4)
    expect(page.locator("#response > div").last).to_have_text(
        "Assistant: Topics: ALPHA"
    )


@pytest.mark.browser
@pytest.mark.parametrize("browser_page", [False, True], indirect=True)
def test_reload_restores_live_history_but_never_cleared_history(
    browser_page: Page,
) -> None:
    page = browser_page
    if page.locator("#login-modal").is_visible():
        page.locator("#invite-code").fill("shared-code")
        page.locator("#login-form button").click()
        expect(page.locator("#login-modal")).to_be_hidden()
    question = (
        "Please remember my professional topic ALPHA. Keep <b>literal</b> as text."
    )
    page.locator("#chat-query").fill(question)
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")

    for cleared in (False, True):
        if cleared:
            page.locator("#clear-chat").click()
            expect(page.locator("#response")).to_be_empty()
        with page.expect_response(
            lambda response: response.request.method == "GET"
            and response.url.endswith("/chat/conversation"),
            timeout=3000,
        ) as restored:
            page.reload()
        assert restored.value.status == 200
        page.add_style_tag(content=".hidden { display: none !important; }")
        expect(page.locator("#login-modal")).to_be_hidden()
        expect(page.locator("#submit-btn")).to_be_enabled()
        if cleared:
            expect(page.locator("#response")).to_be_empty()
        else:
            expect(page.locator("#response > div")).to_have_text(
                [
                    f"You: {question}",
                    "Assistant: Topics: ALPHA",
                ]
            )


@pytest.mark.browser
def test_failed_restore_requires_retry_before_accepting_more_questions(
    browser_page: Page,
) -> None:
    page = browser_page
    page.locator("#chat-query").fill("Please remember my professional topic ALPHA.")
    page.locator("#submit-btn").click()
    expect(page.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    pattern = "**/chat/conversation"
    page.route(
        pattern,
        lambda route: (
            route.abort() if route.request.method == "GET" else route.continue_()
        ),
    )
    page.reload()
    expect(page.locator("#chat-status")).to_have_text(
        "Could not restore the conversation. Reload to retry."
    )
    expect(page.locator("#submit-btn")).to_be_disabled()
    expect(page.locator("#clear-chat")).to_be_disabled()

    page.unroute(pattern)
    page.reload()
    expect(page.locator("#submit-btn")).to_be_enabled()
    expect(page.locator("#response > div")).to_have_text(
        [
            "You: Please remember my professional topic ALPHA.",
            "Assistant: Topics: ALPHA",
        ]
    )


@pytest.mark.browser
def test_tabs_share_completed_turns_and_clear_without_syncing_other_profiles(
    browser_page: Page,
) -> None:
    first = browser_page
    first.locator("#chat-query").fill("Please remember my professional topic ALPHA.")
    first.locator("#submit-btn").click()
    expect(first.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")

    second = first.context.new_page()
    second.goto(first.url)
    second.add_style_tag(content=".hidden { display: none !important; }")
    expect(second.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    browser = first.context.browser
    assert browser is not None
    other_profile = browser.new_context()
    try:
        other_profile.route(
            re.compile(r"^https?://(?!127\.0\.0\.1:)"), lambda route: route.abort()
        )
        outsider = other_profile.new_page()
        outsider.goto(first.url)
        expect(outsider.locator("#submit-btn")).to_be_enabled()
        outsider.locator("#chat-query").fill(
            "Please remember my professional topic BETA."
        )
        outsider.locator("#submit-btn").click()
        expect(outsider.locator("#response")).to_contain_text("Assistant: Topics: BETA")

        second.locator("#chat-query").fill(
            "Which professional topic did I mention earlier?"
        )
        second.locator("#submit-btn").click()
        expect(second.locator("#response > div")).to_have_count(4)
        expect(first.locator("#response > div")).to_have_text(
            [
                "You: Please remember my professional topic ALPHA.",
                "Assistant: Topics: ALPHA",
                "You: Which professional topic did I mention earlier?",
                "Assistant: Topics: ALPHA",
            ]
        )
        expect(outsider.locator("#response > div")).to_have_count(2)
        expect(outsider.locator("#response")).not_to_contain_text("ALPHA")

        second.locator("#clear-chat").click()
        expect(second.locator("#response")).to_be_empty()
        expect(first.locator("#response")).to_be_empty()
        expect(outsider.locator("#response")).to_contain_text("Assistant: Topics: BETA")
    finally:
        other_profile.close()


@pytest.mark.browser
@pytest.mark.parametrize("browser_page", [True], indirect=True)
@pytest.mark.parametrize("transition", ["clear", "logout_login"])
def test_tabs_discard_pending_answers_after_clear_or_auth_changes(
    browser_page: Page, model_server: ModelServer, transition: str
) -> None:
    first = browser_page
    first.locator("#invite-code").fill("shared-code")
    first.locator("#login-form button").click()
    expect(first.locator("#login-modal")).to_be_hidden()
    first.locator("#chat-query").fill("Please remember my professional topic ALPHA.")
    first.locator("#submit-btn").click()
    expect(first.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    second = first.context.new_page()
    second.goto(first.url)
    second.add_style_tag(content=".hidden { display: none !important; }")
    expect(second.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    first.clock.fast_forward(3001)
    model_server.pause_next_answer = True
    first.locator("#chat-query").fill("Which professional topic did I mention earlier?")
    with first.expect_request(
        lambda request: request.method == "POST" and request.url.endswith("/chat")
    ):
        first.locator("#submit-btn").click()

    try:
        assert model_server.started.wait(timeout=5), "Model request never started"
        if transition == "clear":
            second.locator("#clear-chat").click()
        else:
            second.locator("#logout-btn").click()
            expect(second.locator("#login-modal")).to_be_visible()
            expect(first.locator("#login-modal")).to_be_visible()
            expect(first.locator("#user-info")).to_be_hidden()
            expect(first.locator("#response")).to_be_empty()
            second.locator("#invite-code").fill("shared-code")
            second.locator("#login-form button").click()
        expect(first.locator("#response")).to_be_empty()
        expect(first.locator("#login-modal")).to_be_hidden()
        expect(first.locator("#user-info")).to_be_visible()
        with first.expect_response("**/chat") as pending:
            model_server.release.set()
        assert pending.value.status == 409
        expect(first.locator("#response")).to_be_empty()
    finally:
        model_server.release.set()

    first.clock.fast_forward(3001)
    first.locator("#chat-query").fill("Which professional topic did I mention earlier?")
    first.locator("#submit-btn").click()
    expect(first.locator("#response")).to_contain_text("Assistant: Topics:")
    expect(second.locator("#response > div")).to_have_text(
        ["You: Which professional topic did I mention earlier?", "Assistant: Topics:"]
    )


@pytest.mark.browser
def test_busy_tab_keeps_the_question_for_explicit_retry(
    browser_page: Page, model_server: ModelServer
) -> None:
    first = browser_page
    first.locator("#chat-query").fill("Please remember my professional topic ALPHA.")
    first.locator("#submit-btn").click()
    expect(first.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    second = first.context.new_page()
    second.goto(first.url)
    expect(second.locator("#response")).to_contain_text("Assistant: Topics: ALPHA")
    first.clock.fast_forward(3001)
    model_server.pause_next_answer = True
    first.locator("#chat-query").fill("Which professional topic did I mention earlier?")
    with first.expect_request("**/chat"):
        first.locator("#submit-btn").click()
    question = "Please remember my professional topic BETA."
    try:
        assert model_server.started.wait(timeout=5), "Model request never started"
        second.locator("#chat-query").fill(question)
        with second.expect_response("**/chat") as rejected:
            second.locator("#submit-btn").click()
        assert rejected.value.status == 409
        expect(second.locator("#chat-query")).to_have_value(question)
        expect(second.locator("#chat-status")).to_have_text(
            "Conversation is busy. Please wait for the current answer."
        )
        expect(second.locator("#response > div")).to_have_count(2)
        with first.expect_response("**/chat"):
            model_server.release.set()
        expect(second.locator("#response > div")).to_have_count(4)
        expect(second.locator("#chat-query")).to_have_value(question)
    finally:
        model_server.release.set()

    second.clock.fast_forward(3001)
    second.locator("#submit-btn").click()
    expect(second.locator("#response > div").last).to_have_text(
        "Assistant: Topics: ALPHA, BETA"
    )
    expect(first.locator("#response > div")).to_have_count(6)


@pytest.mark.browser
def test_fresh_tabs_bootstrap_one_session_before_parallel_generation(
    browser_page: Page, model_server: ModelServer, preparation_gate: PreparationGate
) -> None:
    first = browser_page
    second = first.context.new_page()
    second.goto(first.url)
    expect(second.locator("#submit-btn")).to_be_enabled()
    preparation_gate.pause_next = True
    model_server.pause_next_answer = True
    first.locator("#chat-query").fill("Please remember my professional topic ALPHA.")
    first.locator("#submit-btn").click()
    try:
        assert preparation_gate.started.wait(timeout=5), "Bootstrap never started"
        second.locator("#chat-query").fill(
            "Please remember my professional topic BETA."
        )
        second.locator("#submit-btn").click()
        # Let an uncoordinated second tab reach the model before releasing the
        # first bootstrap. Correct coordination keeps it waiting instead.
        model_server.started.wait(timeout=2)
        with first.context.expect_event(
            "response",
            predicate=lambda response: response.url.endswith("/chat")
            and response.status == 409,
            timeout=3000,
        ) as rejected:
            preparation_gate.release.set()
        assert model_server.started.wait(timeout=5), "Model request never started"
        rejected_question = rejected.value.request.post_data_json["query"]
        with first.context.expect_event(
            "response",
            predicate=lambda response: response.url.endswith("/chat")
            and response.status == 200,
        ) as accepted:
            model_server.release.set()
        accepted_question = accepted.value.request.post_data_json["query"]
        topic = "ALPHA" if "ALPHA" in accepted_question else "BETA"
        for page in (first, second):
            expect(page.locator("#response > div")).to_have_text(
                [f"You: {accepted_question}", f"Assistant: Topics: {topic}"]
            )
        assert sorted(
            page.locator("#chat-query").input_value() for page in (first, second)
        ) == sorted(["", rejected_question])
    finally:
        preparation_gate.release.set()
        model_server.release.set()


@pytest.mark.browser
def test_unavailable_browser_coordination_preserves_input_without_sending_it(
    browser_page: Page,
) -> None:
    page = browser_page
    page.add_init_script(
        "Object.defineProperty(navigator, 'locks', {value: undefined});"
    )
    page.reload()
    expect(page.locator("#submit-btn")).to_be_enabled()
    requests: list[str] = []
    page.on("request", lambda request: requests.append(request.url))
    question = "Please remember my professional topic ALPHA."
    page.locator("#chat-query").fill(question)
    page.locator("#submit-btn").click()
    expect(page.locator("#chat-status")).to_have_text(
        "Session setup requires a browser with Web Locks over HTTPS or localhost."
    )
    expect(page.locator("#chat-query")).to_have_value(question)
    expect(page.locator("#response")).to_be_empty()
    assert not any(url.endswith("/chat") for url in requests)
    assert page.request.get(f"{page.url.rstrip('/')}/chat/conversation").json() == {
        "messages": []
    }


@pytest.fixture
def preview_app(visitors):
    """Serve the Vite build with a synthetic, readable resume."""
    from app.config import Profile

    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=100)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 10 Tf 10 50 Td (Synthetic CV) Tj ET")
    page[NameObject("/Contents")] = content
    writer.write(main.config.data.cv_path)
    main.config.candidate.profile = Profile(
        role="Transit engineer",
        bio="I track network reliability.",
        topics=["Transit", "Python"],
        actions=["chat", "projects", "skills", "summary"],
        projects="A synthetic project.",
        project_options={"route-watch": "Route Watch ALPHA"},
    )
    application = visitors[0].app
    application.add_api_route("/v2", main.profile_preview)
    application.add_api_route("/api/v1/profile", main.public_profile)
    application.add_api_route("/resume", main.download_resume)
    application.mount("/v2/assets", StaticFiles(directory="frontend/dist/assets"))


def submit_summary(client, identifier, **options):
    return client.post(
        "/api/v1/messages",
        json={
            "action": "summary",
            "conversation_id": identifier,
            "client_message_id": "summary-1",
            "style": "bullet",
            **options,
        },
    )


@pytest.mark.parametrize("conversation_database", [False, True], indirect=True)
def test_summary_rejections_and_provider_failure_leave_no_turn(visitors, model_server):
    client = visitors[0]
    profile = main.config.candidate.profile
    profile.actions = ["chat"]
    identifier = client.post("/api/v1/conversations").json()["id"]
    assert submit_summary(client, identifier).status_code == 403
    profile.actions = ["chat", "summary"]
    assert submit_summary(client, identifier, style="unknown").status_code == 422
    assert submit_summary(client, identifier, project_id="unknown").status_code == 422
    assert not model_server.summary_inputs
    model_server.fail_summaries = True
    assert submit_summary(client, identifier).status_code == 502
    assert client.get(f"/api/v1/conversations/{identifier}").json()["turns"] == []
    model_server.fail_summaries = False
    assert submit_summary(client, identifier).status_code == 200


@pytest.mark.parametrize("conversation_database", [False, True], indirect=True)
def test_pending_summary_allows_other_chat_and_discards_after_delete(
    visitors, model_server
):
    client, other = visitors
    main.config.candidate.profile.actions = ["chat", "summary"]
    identifier = client.post("/api/v1/conversations").json()["id"]
    second = other.post("/api/v1/conversations").json()["id"]
    # Build with the other visitor's cookies, send through the same ASGI event loop.
    question = other.build_request(
        "POST",
        "/api/v1/messages",
        json={
            "action": "question",
            "conversation_id": second,
            "client_message_id": "other",
            "text": "Discuss ALPHA",
        },
    )
    model_server.pause_next_answer = True
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(submit_summary, client, identifier)
        try:
            assert model_server.started.wait(timeout=5)
            assert submit_summary(client, identifier).status_code == 409
            assert client.send(question).status_code == 200
            assert not pending.done()
            assert (
                client.delete(f"/api/v1/conversations/{identifier}").status_code == 204
            )
        finally:
            model_server.release.set()
        assert pending.result().status_code == 409
    assert client.get("/api/v1/conversations").json() == []


def test_summary_turn_and_retry(visitors, model_server):
    client = visitors[0]
    main.config.candidate.profile.actions = ["chat", "summary"]
    identifier = client.post("/api/v1/conversations").json()["id"]
    response = submit_summary(client, identifier)
    assert response.status_code == 200, response.text
    assert response.json()["type"] == "summary"
    assert client.get(f"/api/v1/conversations/{identifier}").json()["turns"] == [
        response.json()
    ]
    assert submit_summary(client, identifier).status_code == 409
    assert len(model_server.summary_inputs) == 1
    prompt = model_server.summary_inputs[0][0]["content"]
    assert "4-6 concise bullet points" in prompt
    assert 'Start each item with "- "' in prompt


def ask_v2(client: TestClient, identifier: str, text: str, key: str, **extra: str):
    return client.post(
        "/api/v1/messages",
        json={
            "action": "question",
            "conversation_id": identifier,
            "client_message_id": key,
            "text": text,
            **extra,
        },
    )


def test_v2_project_names_are_not_validated_as_visitor_input(visitors, model_server):
    client = visitors[0]
    profile = main.config.candidate.profile
    profile.actions = ["chat", "projects"]
    profile.project_options = {"sky": "Weather charts"}
    identifier = client.post("/api/v1/conversations").json()["id"]
    limit = main.config.security.max_query_length
    longest = "Discuss ALPHA ".ljust(limit, "x")
    for key, text in enumerate(["Discuss ALPHA", longest]):
        result = ask_v2(client, identifier, text, str(key), project_id="sky")
        assert result.status_code == 200, result.text
        assert result.json()["question"] == text
    blocked = ask_v2(client, identifier, "Any sports?", "blocked", project_id="sky")
    assert blocked.status_code == 422
    assert model_server.answer_requests == 2


def test_v2_rejected_questions_explain_the_reason(visitors, model_server):
    client = visitors[0]
    main.config.candidate.profile.actions = ["chat"]
    identifier = client.post("/api/v1/conversations").json()["id"]
    limit = main.config.security.max_query_length
    for text, reason in [
        ("x" * (limit + 1), f"Maximum {limit} characters"),
        ("How is the weather?", "professional qualifications"),
    ]:
        result = ask_v2(client, identifier, text, "example-1")
        assert result.status_code == 422
        assert reason in result.json()["detail"]
    path = f"/api/v1/conversations/{identifier}"
    assert client.get(path).json()["turns"] == []
    assert model_server.answer_requests == 0
    # A rejected attempt leaves its message ID available for the edited question.
    assert ask_v2(client, identifier, "Discuss ALPHA", "example-1").is_success


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_confirm_summary_and_follow_up_after_reload(browser_page, model_server):
    page = browser_page
    page.goto(page.url + "v2")
    page.get_by_role("button", name="Skills").click(timeout=2500)
    expect(page.locator("#details")).to_contain_text("Python")
    page.get_by_role("button", name="Projects", exact=True).click()
    expect(page.locator("#details")).to_contain_text("A synthetic project.")
    field = page.get_by_role("textbox", name="Ask the AI assistant")
    page.get_by_text("Ask about Route Watch ALPHA").click()
    field.fill("Could you summarize this project?")
    page.get_by_role(
        "button", name="Summarize the full profile instead?", exact=True
    ).click(timeout=1500)
    page.get_by_role("button", name="Cancel").click()
    field.press("Enter")
    expect(
        page.get_by_role("region", name="Conversation").get_by_text(
            "Could you summarize this project?", exact=True
        )
    ).to_be_visible()
    assert model_server.answer_requests == 1
    assert not model_server.summary_inputs
    field.fill("Which skills did that mention?")
    page.get_by_role("button", name="Summary", exact=True).click()
    assert not model_server.summary_inputs
    expect(page.get_by_role("button", name="Remove Route Watch ALPHA")).to_be_visible()
    expect(page.locator("#details")).to_contain_text("summary of the full profile")
    with page.expect_request("**/api/v1/messages") as generation:
        page.get_by_role("button", name="Generate summary").click()
    assert "project_id" not in generation.value.post_data_json
    expect(
        page.get_by_text("Example Candidate develops Python software.")
    ).to_be_visible()
    expect(field).to_have_value("Which skills did that mention?")
    page.reload()
    expect(
        page.get_by_text("Example Candidate develops Python software.")
    ).to_be_visible()
    field.fill("Which skills did that mention?")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_have_count(2)
    assert model_server.answer_requests == 2
    assert {
        "role": "assistant",
        "content": "Example Candidate develops Python software.",
    } in model_server.answer_inputs[-1]
    assert len(model_server.summary_inputs) == 1


def capture_next_stream(page):
    # Chromium may discard streaming bodies before Playwright can read them.
    page.evaluate("""() => {
        const original = window.fetch;
        window.fetch = async (...args) => {
            const response = await original(...args);
            if (response.url.endsWith("/api/v1/messages")) {
                window.fetch = original;
                window.messageBody = response.clone().text();
            }
            return response;
        };
    }""")


def stream_events(page):
    page.wait_for_function("window.messageBody !== undefined")
    return [
        json.loads(line) for line in page.evaluate("window.messageBody").splitlines()
    ]


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("width", [360, 1280])
def test_v2_project_follow_up_source_restore_and_clear(browser_page, width):
    page = browser_page
    page.set_viewport_size({"width": width, "height": 800})
    page.goto(page.url + "v2")
    page.get_by_text("Projects", exact=True).click()
    page.get_by_text("Ask about Route Watch ALPHA").click()
    field = page.get_by_role("textbox", name="Ask the AI assistant")
    field.fill("What is it?")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    page.get_by_role("button", name="Remove Route Watch ALPHA").click()
    field.fill("What else?")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_have_count(2)
    page.reload()
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_have_count(2)
    page.get_by_text("Retrieved sources").first.click()
    expect(page.get_by_role("link", name="Resume").first).to_be_visible()
    with page.expect_download() as download:
        page.get_by_role("link", name="Resume").first.click()
    assert download.value.suggested_filename == "CV.pdf"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    delete_current(page)
    expect(page.get_by_text("What else?")).to_have_count(0)
    page.reload()
    expect(field).to_be_visible()
    expect(page.get_by_text("What else?")).to_have_count(0)


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_fresh_tabs_share_busy_and_reset(browser_page, model_server):
    first = browser_page
    first.goto(first.url + "v2")
    second = first.context.new_page()
    second.goto(first.url)
    waiting = second.get_by_role("textbox")
    waiting.fill("Discuss BETA")
    model_server.pause_next_answer = True
    try:
        first.get_by_role("textbox").fill("Discuss ALPHA")
        capture_next_stream(first)
        first.get_by_role("button", name="Send").click()
        assert model_server.started.wait(timeout=5)
        waiting.press("Enter")
        expect(second.get_by_role("alert")).to_contain_text("busy")
        expect(waiting).to_have_value("Discuss BETA")
        delete_current(second)
        expect(first.get_by_role("status")).to_have_count(0)
        model_server.release.set()
        frames = stream_events(first)
        assert [f["event"] for f in frames] == ["start", "progress", "error"]
        assert frames[-1]["status"] == 409
        expect(first.get_by_text("Topics: ALPHA")).to_have_count(0)
    finally:
        model_server.release.set()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_expiry_notifies_tabs_and_failed_attempts_stay_editable(
    browser_page, clock, model_server
):
    main.config.candidate.profile.architecture_panel = True
    page = browser_page
    page.goto(page.url + "v2")
    page.locator("summary").filter(has_text="How it works").click()
    report = page.get_by_role("region", name="Your request")
    other = page.context.new_page()
    other.goto(page.url)
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(other.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    clock.advance(main.config.conversation_idle_minutes * 60)
    field.fill("Discuss BETA")
    field.press("Enter")
    for tab in (page, other):
        expect(tab.get_by_role("alert")).to_contain_text("expired")
        expect(tab.get_by_text("Topics: ALPHA")).to_have_count(0)
    expect(field).to_have_value("Discuss BETA")
    expect(report).to_have_count(0)
    assert model_server.answer_requests == 1
    model_server.fail_answers = True
    field.press("Enter")
    expect(page.get_by_role("alert")).to_contain_text("Could not answer")
    expect(field).to_have_value("Discuss BETA")
    expect(report).to_contain_text("Failed")
    expect(report).not_to_contain_text("Save turn")
    model_server.fail_answers = False
    field.fill("More about BETA")
    field.press("Enter")
    expect(other.get_by_text("Topics: BETA", exact=True)).to_be_visible()
    expect(other.get_by_text("Discuss BETA")).to_have_count(0)
    expect(report).not_to_contain_text("Failed")
    expect(report).to_contain_text("Save turn")
    page.route("**/api/v1/conversations/*", lambda route: route.abort())
    delete_current(page)
    expect(page.get_by_role("alert")).to_contain_text("Could not clear")
    expect(page.get_by_text("Topics: BETA")).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("browser_page", [True], indirect=True)
def test_v2_login_and_logout_discard_pending_turns_across_tabs(
    browser_page, model_server
):
    page = browser_page
    page.goto(page.url + "v2")
    other = page.context.new_page()
    other.goto(page.url)
    code = page.get_by_label("Invite code")
    expect(code).to_be_visible(timeout=3000)
    code.fill("incorrect")
    code.press("Enter")
    expect(page.get_by_role("alert")).to_contain_text("Invalid invite")
    code.fill("shared-code")
    code.press("Enter")
    expect(other.get_by_role("button", name="Log out")).to_be_visible()
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(other.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    model_server.pause_next_answer = True
    try:
        field.fill("Discuss BETA")
        capture_next_stream(page)
        field.press("Enter")
        assert model_server.started.wait(timeout=5)
        other.get_by_role("button", name="Log out").click()
        expect(code).to_be_visible()
        model_server.release.set()
        frames = stream_events(page)
        assert [f["event"] for f in frames] == ["start", "progress", "error"]
        assert frames[-1]["status"] == 409
        for tab in (page, other):
            expect(tab.get_by_text("Topics: ALPHA")).to_have_count(0)
            expect(tab.get_by_label("Invite code")).to_be_visible()
    finally:
        model_server.release.set()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_restore_failure_requires_retry_and_missing_locks_keep_the_draft(
    browser_page, model_server
):
    page = browser_page
    page.add_init_script(
        "Object.defineProperty(navigator, 'locks', {value: undefined})"
    )
    page.route("**/api/v1/history", lambda route: route.abort(), times=1)
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    expect(page.get_by_role("alert")).to_contain_text("Could not load")
    send = page.get_by_role("button", name="Send")
    expect(send).to_be_disabled()
    retry = page.get_by_role("button", name="Retry")
    expect(retry).to_be_visible(timeout=2000)
    retry.click()
    send.click()
    expect(page.get_by_role("alert")).to_contain_text("Web Locks")
    expect(field).to_have_value("Discuss ALPHA")
    expect(field).to_be_editable()
    assert model_server.answer_requests == 0


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("panel", [False, True])
def test_v2_lost_response_can_be_retried_without_duplicate_inference(
    browser_page, model_server, panel
):
    main.config.candidate.profile.architecture_panel = panel
    page = browser_page
    page.goto(page.url + "v2")
    if panel:
        page.get_by_text("How it works", exact=True).click()

    def lose_response(route):
        header = route.request.headers.get("x-chatcv-progress")
        assert header == ("stages" if panel else None)
        assert route.fetch().ok
        route.abort()

    page.route("**/api/v1/messages", lose_response, times=1)
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(page.get_by_role("alert")).to_contain_text("Could not answer")
    expect(field).to_have_value("Discuss ALPHA")
    field.press("Enter")
    expect(field).to_have_value("")
    assert model_server.answer_requests == 1
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_have_count(1)
    expect(page.get_by_role("region", name="Your request")).to_have_count(0)


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize(
    "missing", ["all", "request", "retrieval", "answer", "history", "summary"]
)
def test_v2_incomplete_progress_falls_back_to_examples(browser_page, missing):
    main.config.candidate.profile.architecture_panel = True
    page = browser_page
    page.goto(page.url + "v2")
    page.get_by_text("How it works", exact=True).click()

    def omit_progress(route):
        response = route.fetch()
        frames = [json.loads(line) for line in response.text().splitlines()]
        remaining = [
            frame
            for frame in frames
            if frame["event"] != "progress"
            or (
                missing != "all"
                and (frame["stage"], frame["status"]) != (missing, "completed")
            )
        ]
        assert len(remaining) < len(frames)
        route.fulfill(
            response=response,
            body="".join(json.dumps(frame) + "\n" for frame in remaining),
        )

    page.route("**/api/v1/messages", omit_progress, times=1)
    field = page.get_by_role("textbox")
    if missing == "summary":
        page.get_by_role("button", name="Summary", exact=True).click()
        page.get_by_role("button", name="Generate summary").click()
        answer = "Example Candidate develops Python software."
    else:
        field.fill("Discuss ALPHA")
        field.press("Enter")
        answer = "Topics: ALPHA"
    expect(page.get_by_text(answer, exact=True)).to_be_visible()
    expect(field).to_be_editable()
    expect(page.get_by_role("alert")).to_have_count(0)
    expect(page.get_by_role("region", name="Your request")).to_have_count(0)
    expect(page.get_by_role("combobox", name="Illustrative example")).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_reload_after_expiry_allows_a_fresh_submission(browser_page, clock):
    page = browser_page
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    clock.advance(main.config.conversation_idle_minutes * 60)
    page.reload()
    expect(page.get_by_role("alert")).to_contain_text("expired")
    field.fill("Discuss BETA")
    expect(page.get_by_role("button", name="Send")).to_be_enabled(timeout=2000)
    field.press("Enter")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("conversation_capacity", [1], indirect=True)
def test_v2_capacity_preserves_draft_until_a_slot_is_free(browser_page, visitors):
    page = browser_page
    page.goto(page.url + "v2")
    other = visitors[1]
    identifier = other.post("/api/v1/conversations").json()["id"]
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    page.get_by_role("button", name="Send").click()
    expect(page.get_by_role("alert")).to_contain_text("capacity", timeout=2000)
    expect(field).to_have_value("Discuss ALPHA")
    assert other.delete(f"/api/v1/conversations/{identifier}").status_code == 204
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_stale_tab_recovers_after_deletion_without_broadcast(
    browser_page, model_server
):
    page = browser_page
    page.add_init_script(
        "Object.defineProperty(window, 'BroadcastChannel', {value: undefined})"
    )
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    page.get_by_role("button", name="Send").click()
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    other = page.context.new_page()
    other.goto(page.url)
    delete_current(other)
    expect(other.get_by_text("Topics: ALPHA")).to_have_count(0)
    field.fill("Discuss BETA")
    field.press("Enter")
    expect(page.get_by_role("alert")).to_contain_text("reset", timeout=2000)
    expect(page.get_by_text("Topics: ALPHA")).to_have_count(0)
    expect(field).to_have_value("Discuss BETA")
    assert model_server.answer_requests == 1
    field.press("Enter")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_rejected_question_shows_the_reason_and_stays_editable(browser_page):
    page = browser_page
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("How is the weather?")
    field.press("Enter")
    expect(page.get_by_role("alert")).to_contain_text("professional qualifications")
    expect(field).to_have_value("How is the weather?")


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("loss", ["restart", "pruned"])
def test_v2_clear_recovers_when_the_conversation_is_already_gone(
    browser_page, visitors, clock, loss
):
    page = browser_page
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    answer = page.get_by_text("Topics: ALPHA", exact=True)
    expect(answer).to_be_visible()
    if loss == "restart":
        visitors[0].app.state.conversations = None
    else:
        clock.advance(main.config.conversation_idle_minutes * 60)
        listing = page.url.removesuffix("v2") + "api/v1/conversations"
        assert page.request.get(listing).status == 409
    delete_current(page)
    expect(answer).to_have_count(0)
    expect(page.get_by_role("alert")).to_have_count(0)
    field.fill("Discuss BETA")
    field.press("Enter")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_restored_empty_conversation_keeps_the_profile(browser_page, model_server):
    page = browser_page
    page.goto(page.url + "v2")
    model_server.fail_answers = True
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(page.get_by_role("alert")).to_contain_text("Could not answer")
    with page.expect_response("**/api/v1/conversations/*") as restored:
        page.reload()
    assert restored.value.json()["turns"] == []
    expect(page.get_by_text("I track network reliability.")).to_be_visible()
    expect(page.get_by_role("region", name="Conversation")).to_have_count(0)
    model_server.fail_answers = False
    field.fill("Discuss BETA")
    field.press("Enter")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_remote_clear_keeps_an_unsent_draft_and_project(browser_page):
    page = browser_page
    page.goto(page.url + "v2")
    other = page.context.new_page()
    other.goto(page.url)
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(other.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    other.get_by_role("button", name="Projects").click()
    other.get_by_text("Ask about Route Watch ALPHA").click()
    draft = other.get_by_role("textbox")
    draft.fill("An unsent draft")
    delete_current(page)
    expect(other.get_by_role("alert")).to_contain_text("reset")
    expect(other.get_by_text("Topics: ALPHA", exact=True)).to_have_count(0)
    expect(draft).to_have_value("An unsent draft")
    expect(other.get_by_role("button", name="Remove Route Watch ALPHA")).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("browser_page", [True], indirect=True)
def test_v2_lost_login_keeps_the_draft_but_logout_discards_it(browser_page):
    page = browser_page
    page.goto(page.url + "v2")
    code = page.get_by_label("Invite code")
    code.fill("shared-code")
    code.press("Enter")
    field = page.get_by_role("textbox", name="Ask the AI assistant")
    page.get_by_role("button", name="Projects").click()
    page.get_by_text("Ask about Route Watch ALPHA").click()
    field.fill("Discuss BETA")
    page.context.clear_cookies(name="session_token")
    field.press("Enter")
    expect(code).to_be_visible()
    expect(page.get_by_role("alert")).to_contain_text("Log in again")
    code.fill("shared-code")
    code.press("Enter")
    expect(field).to_have_value("Discuss BETA")
    expect(page.get_by_role("button", name="Remove Route Watch ALPHA")).to_be_visible()
    expect(page.get_by_role("alert")).to_have_count(0)
    page.get_by_role("button", name="Log out").click()
    code.fill("shared-code")
    code.press("Enter")
    expect(field).to_have_value("")


def test_restart_recovers_completed_turns(visitors, tmp_path, monkeypatch):
    client, other = visitors
    monkeypatch.setattr(main.config, "conversation_db", str(tmp_path / "chat.sqlite3"))
    main.config.candidate.profile.actions = ["chat", "summary"]
    identifier = client.post("/api/v1/conversations").json()["id"]
    second = client.post("/api/v1/conversations").json()["id"]
    foreign = other.post("/api/v1/conversations").json()["id"]
    answer = ask_v2(client, identifier, "Discuss ALPHA", "first")
    summary = submit_summary(client, identifier)
    assert answer.status_code == summary.status_code == 200
    client.app.state.conversations.close()
    del client.app.state.conversations
    assert [item["id"] for item in client.get("/api/v1/conversations").json()] == [
        identifier,
        second,
    ]
    assert client.get(f"/api/v1/conversations/{foreign}").status_code == 404
    assert client.get(f"/api/v1/conversations/{identifier}").json()["turns"] == [
        answer.json(),
        summary.json(),
    ]
    assert submit_summary(client, identifier).status_code == 409
    assert (
        ask_v2(client, identifier, "Discuss BETA", "next").json()["text"]
        == "Topics: ALPHA, BETA"
    )


@pytest.mark.parametrize("durable", [True, False])
def test_completed_messages_have_stable_identity_and_roles(tmp_path, durable):
    import sqlite3
    from time import time

    from app.modules.messages import Turn

    before = time()
    path = tmp_path / "synthetic.db"
    restored = tmp_path / "restored.db"
    options = {"max_turns": 1, "idle_seconds": 60, "capacity": 2}
    store = conversations.ConversationStore(
        database=str(path) if durable else "", **options
    )
    token, identifier = store.create(None)
    chat = store.resolve(token, identifier)
    with chat.reserve_generation("one").running() as revision:
        chat.append_turn(
            "Synthetic question",
            Turn(
                type="answer",
                request_id="synthetic",
                client_message_id="one",
                question="Synthetic question",
                text="Synthetic result",
                sources=[],
            ),
            revision=revision,
        )
    assert all(before <= msg.created_at <= time() for msg in chat.messages())
    messages = chat.messages()
    store.close()
    assert [msg.role for msg in messages] == ["user", "assistant"]
    if not durable:
        return
    with sqlite3.connect(path) as source, sqlite3.connect(restored) as target:
        source.backup(target)
    assert token.encode() not in restored.read_bytes()
    recovered = conversations.ConversationStore(database=str(restored), **options)
    assert recovered.resolve(token, identifier).messages() == messages
    recovered.close()
    assert [(m.role, m.content) for m in messages] == [
        ("user", "Synthetic question"),
        ("assistant", "Synthetic result"),
    ]
    assert len({m.id for m in messages}) == 2
    assert all(m.created_at > 0 for m in messages)


@pytest.mark.parametrize("conversation_max_turns", [1], indirect=True)
def test_retry_after_eviction_never_runs_model_again(
    visitors, model_server, tmp_path, monkeypatch
):
    client = visitors[0]
    monkeypatch.setattr(main.config, "conversation_db", str(tmp_path / "bounded.db"))
    main.config.candidate.profile.actions = ["chat"]
    identifier = client.post("/api/v1/conversations").json()["id"]
    assert ask_v2(client, identifier, "Discuss ALPHA", "first").status_code == 200
    assert ask_v2(client, identifier, "Discuss BETA", "second").status_code == 200
    client.app.state.conversations.close()
    del client.app.state.conversations
    assert ask_v2(client, identifier, "Discuss ALPHA", "first").status_code == 409
    assert model_server.answer_requests == 2
    assert len(client.get(f"/api/v1/conversations/{identifier}").json()["turns"]) == 1


def test_active_chat_has_absolute_retention_deadline(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(conversations, "time", clock)
    options = {
        "database": str(tmp_path / "expiry.db"),
        "max_turns": 3,
        "idle_seconds": 120,
        "capacity": 1,
        "retention_seconds": 180,
    }
    store = conversations.ConversationStore(**options)
    token, identifier = store.create(None)
    clock.advance(100)
    from app.modules.messages import Turn

    chat = store.resolve(token, identifier)
    with chat.reserve_generation().running() as revision:
        chat.append_turn(
            "Example",
            Turn(
                type="summary",
                request_id="synthetic",
                question="Example",
                text="Result",
                sources=[],
            ),
            revision=revision,
        )
    clock.advance(80)
    fresh = conversations.ConversationStore(**options)
    with pytest.raises(conversations.ConversationExpired):
        fresh.resolve(token, identifier)
    fresh.create(None)


def test_lower_limit_applies_before_first_read_after_restart(
    visitors, monkeypatch, tmp_path
):
    client = visitors[0]
    monkeypatch.setattr(
        main.config, "conversation_db", str(tmp_path / "window.sqlite3")
    )
    for topic in ["ALPHA", "BETA"]:
        assert (
            client.post("/chat", json={"query": f"Discuss {topic}"}).status_code == 200
        )
    client.app.state.conversations.close()
    del client.app.state.conversations
    monkeypatch.setattr(main.config, "conversation_max_turns", 1)
    assert [
        item["content"] for item in client.get("/chat/conversation").json()["messages"]
    ] == ["Discuss BETA", "Topics: ALPHA, BETA"]


def test_history_only_previews_owned_questions_and_reports_limits(
    visitors, preview_app
):
    client, other = visitors[:2]
    chat = client.post("/api/v1/conversations").json()["id"]
    assert ask_v2(client, chat, "Discuss ALPHA", "first").status_code == 200
    response = client.get("/api/v1/history")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    history = response.json()
    assert history["chats"] == [{"id": chat, "title": "Discuss ALPHA"}]
    assert history["session_hours"] is None
    assert history["idle_minutes"] == main.config.conversation_idle_minutes
    assert history["retention_hours"] == main.config.conversation_retention_hours
    assert history["persistent"] == bool(main.config.conversation_db)
    assert other.get("/api/v1/history").json()["chats"] == []


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("width", [320, 1280])
def test_v2_history_switches_context_and_restores_selection(browser_page, width):
    page = browser_page
    page.set_viewport_size({"width": width, "height": 720})
    page.emulate_media(color_scheme="dark" if width == 320 else "light")
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    field.fill("Private draft")
    trigger = page.get_by_role("button", name="Chat history")
    trigger.click()
    panel = page.get_by_role("dialog")
    expect(
        panel.get_by_role("button", name="Discuss ALPHA", exact=True)
    ).to_have_attribute("aria-current", "true")
    expect(panel).to_contain_text("inactivity")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.keyboard.press("Escape")
    expect(trigger).to_be_focused()
    page.get_by_role("button", name="New chat", exact=True).click()
    expect(page.get_by_text("Empty chat", exact=True).first).to_be_visible()
    expect(field).to_have_value("")
    field.fill("Discuss BETA")
    field.press("Enter")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()
    trigger.click()
    panel.get_by_role("button", name="Discuss ALPHA", exact=True).click()
    expect(field).to_have_value("Private draft")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    page.reload()
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    expect(page.get_by_text("Topics: BETA", exact=True)).to_have_count(0)


def delete_current(page):
    panel = open_history(page)
    panel.get_by_role("listitem").filter(
        has=page.locator('[aria-current="true"]')
    ).get_by_role("button", name="Delete ").click()
    page.get_by_role("button", name="Delete chat", exact=True).click()


def open_history(page):
    page.get_by_role("button", name="Chat history").click()
    return page.get_by_role("dialog")


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_delete_only_the_confirmed_chat_across_tabs(browser_page):
    page = browser_page
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    other = page.context.new_page()
    other.goto(page.url)
    expect(other.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    page.get_by_role("button", name="New chat", exact=True).click()
    expect(page.get_by_text("Empty chat", exact=True).first).to_be_visible()
    expect(field).to_have_value("")
    field.fill("Discuss BETA")
    field.press("Enter")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()
    field.fill("Stay here")
    panel = open_history(page)
    remove = panel.get_by_role("button", name="Delete Discuss ALPHA")
    remove.click(timeout=2000)
    page.get_by_role("button", name="Cancel").click()
    expect(remove).to_be_focused()
    expect(other.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    remove.click()
    page.get_by_role("button", name="Delete chat", exact=True).click()
    expect(other.get_by_text("Topics: ALPHA", exact=True)).to_have_count(0)
    expect(other.get_by_text("Topics: BETA", exact=True)).to_have_count(0)
    expect(field).to_have_value("Stay here")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()
    page.reload()
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()
    expect(
        open_history(page).get_by_role("button", name="Discuss ALPHA")
    ).to_have_count(0)


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_background_answer_does_not_replace_selected_chat(
    browser_page, model_server
):
    main.config.candidate.profile.architecture_panel = True
    page = browser_page
    page.goto(page.url + "v2")
    page.locator("summary").filter(has_text="How it works").click()
    report = page.get_by_role("region", name="Your request")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    model_server.pause_next_answer = True
    try:
        field.fill("Discuss BETA")
        capture_next_stream(page)
        field.press("Enter")
        assert model_server.started.wait(timeout=5)
        page.get_by_role("button", name="New chat", exact=True).click()
        expect(field).to_be_editable()
        field.fill("Separate draft")
        expect(report).to_have_count(0)
        model_server.release.set()
        assert stream_events(page)[-1]["event"] == "complete"
        expect(report).to_have_count(0)
        expect(page.get_by_text("Topics: ALPHA, BETA", exact=True)).to_have_count(0)
        expect(field).to_have_value("Separate draft")
        open_history(page).get_by_role(
            "button", name="Discuss ALPHA", exact=True
        ).click()
        expect(page.get_by_text("Topics: ALPHA, BETA", exact=True)).to_be_visible()
        expect(field).to_have_value("")
        expect(report).to_have_count(0)
    finally:
        model_server.release.set()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_expired_chat_cannot_redirect_a_retry_to_a_sibling(browser_page, clock):
    page = browser_page
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    field.fill("First draft")
    clock.advance(60)
    page.get_by_role("button", name="New chat", exact=True).click()
    expect(page.get_by_text("Empty chat", exact=True).first).to_be_visible()
    field.fill("Discuss BETA")
    field.press("Enter")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()
    field.fill("Second draft")
    open_history(page).get_by_role("button", name="Discuss ALPHA", exact=True).click()
    expect(field).to_have_value("First draft")
    clock.advance(main.config.conversation_idle_minutes * 60 - 60)
    field.press("Enter")
    expect(page.get_by_role("alert")).to_contain_text("expired")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_have_count(0)
    expect(page.get_by_text("Topics: BETA", exact=True)).to_have_count(0)
    expect(field).to_have_value("First draft")
    open_history(page).get_by_role("button", name="Discuss BETA", exact=True).click()
    expect(field).to_have_value("Second draft")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("case", ["switch", "refresh", "new", "delete"])
def test_v2_history_race(browser_page, clock, case):
    page = browser_page
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    field.fill("First draft")
    clock.advance(60)
    page.get_by_role("button", name="New chat", exact=True).click()
    expect(page.get_by_text("Empty chat", exact=True).first).to_be_visible()
    field.fill("Discuss BETA")
    field.press("Enter")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()
    field.fill("Second draft")
    open_history(page).get_by_role("button", name="Discuss ALPHA", exact=True).click()
    expect(field).to_have_value("First draft")
    if case == "new":
        clock.advance(main.config.conversation_idle_minutes * 60)
        page.get_by_role("button", name="New chat").click()
        expect(page.get_by_role("alert")).to_contain_text("expired", timeout=1500)
        expect(page.get_by_text("Topics: ALPHA")).to_have_count(0)
        return
    if case == "delete":
        delete_current(page)
        expect(field).to_have_value("Second draft", timeout=1500)
        return
    held = []
    if case == "refresh":
        page.route(
            "**/api/v1/conversations/*", lambda route: held.append(route), times=1
        )
    else:
        clock.advance(main.config.conversation_idle_minutes * 60 - 60)
    with page.expect_request("**/api/v1/conversations/*"):
        open_history(page).get_by_role(
            "button", name="Discuss BETA", exact=True
        ).click()
    if case == "refresh":
        other = page.context.new_page()
        other.goto(page.url)
        with page.expect_request("**/api/v1/conversations/*"):
            other.get_by_role("button", name="New chat").click()
        held[0].continue_()
    expect(field).to_have_value("Second draft", timeout=1500)
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("browser_page", [True], indirect=True)
def test_v2_session_history(browser_page):
    page = browser_page
    page.goto(page.url + "v2")
    code = page.get_by_label("Invite code")
    code.fill("shared-code")
    code.press("Enter")
    field = page.get_by_role("textbox", name="Ask the AI assistant")
    page.get_by_role("button", name="New chat").click()
    expect(page.get_by_text("Empty chat", exact=True).first).to_be_visible()
    page.get_by_role("button", name="Projects").click()
    page.get_by_text("Ask about Route Watch ALPHA").click()
    field.fill("Discuss BETA")
    page.context.clear_cookies(name="session_token")
    open_history(page).get_by_role("button", name="Empty chat", exact=True).click()
    expect(code).to_be_visible()
    expect(page.get_by_role("alert")).to_contain_text("Log in again")
    code.fill("shared-code")
    code.press("Enter")
    expect(field).to_have_value("Discuss BETA")
    expect(page.get_by_role("button", name="Remove Route Watch ALPHA")).to_be_visible()
    expect(page.get_by_role("alert")).to_have_count(0)


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("browser_page", [True], indirect=True)
@pytest.mark.parametrize("action", ["queued", "late"])
def test_history_session_boundary(browser_page, action):
    page = browser_page
    page.goto(page.url + "v2")

    def login(tab):
        code = tab.get_by_label("Invite code")
        code.fill("shared-code")
        code.press("Enter")
        expect(tab.get_by_role("button", name="Log out")).to_be_visible()

    login(page)
    new = page.get_by_role("button", name="New chat")
    new.click()
    expect(new).to_be_enabled()
    other = page.context.new_page()
    other.goto(page.url)
    expect(other.get_by_role("button", name="Log out")).to_be_visible()
    held = []
    if action == "queued":
        page.evaluate("""async () => {
          await new Promise(ready => {
            navigator.locks.request("chatcv-visitor-bootstrap", () =>
              new Promise(resolve => { window.releaseLock = resolve; ready() }))
          })
        }""")
        new.click()
        expect(new).to_be_disabled()
        other.get_by_role("button", name="Log out").click()
        expect(page.get_by_label("Invite code")).to_be_visible()
    else:
        page.route("**/api/v1/conversations/*", lambda route: held.append(route))
        page.context.clear_cookies(name="session_token")
        with page.expect_request("**/api/v1/conversations/*"):
            delete_current(page)
        response = held[0].fetch()
        assert response.status == 401
        other.reload()
    login(other)
    expect(new).to_be_enabled()
    if action == "queued":
        page.evaluate("window.releaseLock()")
        page.evaluate("navigator.locks.request('chatcv-visitor-bootstrap', () => true)")
        assert page.request.get(page.url[:-2] + "api/v1/history").json()["chats"] == []
    else:
        with page.expect_response("**/api/v1/conversations/*"):
            held[0].fulfill(response=response)
        page.get_by_role("button", name="Chat history").click(timeout=2000)
        expect(page.get_by_role("dialog")).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("mode", ["questions", "full"])
def test_operator_sharing_in_v2(browser_page, monkeypatch, mode):
    monkeypatch.setattr(main.config, "review_mode", mode)
    page = browser_page
    page.goto(page.url + "v2")
    if mode == "full":
        page.get_by_role("button", name="New chat").click()
        page.get_by_role("button", name="Share this chat").click(timeout=4000)
        expect(page.get_by_role("button", name="Withdraw chat")).to_be_visible()
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    page.get_by_role("button", name="Send").click()
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    if mode == "questions":
        page.get_by_role("button", name="Share question").click(timeout=4000)
    with page.expect_response("**/api/v1/conversations/*/review") as withdrawal:
        page.get_by_role(
            "button",
            name="Withdraw question" if mode == "questions" else "Withdraw chat",
        ).click()
    assert withdrawal.value.status == 204
    with page.expect_response("**/api/v1/conversations/*") as restored:
        page.reload()
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    review = restored.value.json()["review"]
    assert not review["full"]
    assert review["questions"] == []
    if mode == "questions":
        expect(page.get_by_role("button", name="Share question")).to_be_visible()
    else:
        expect(page.get_by_role("button", name="Share this chat")).to_have_count(0)
        expect(page.get_by_role("button", name="Withdraw chat")).to_have_count(0)


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("action", ["question", "summary"])
def test_v2_bootstrap_requires_visible_sharing_status(
    browser_page, monkeypatch, model_server, action
):
    monkeypatch.setattr(main.config, "review_mode", "full")
    first = browser_page
    first.goto(first.url + "v2")
    second = first.context.new_page()
    second.goto(first.url)
    field = second.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    send = second.get_by_role("button", name="Send")
    expect(send).to_be_enabled()
    # Delay both broadcast refreshes until after the explicit reconciliation.
    second.evaluate("""() => {
            const original = window.fetch;
            const paused = new Promise(resolve => window.resumeHistory = resolve);
            window.historyReads = 0;
            window.fetch = async (...args) => {
                const response = await original(...args);
                if (args[0] === "/api/v1/history" && ++window.historyReads <= 2) {
                    await paused;
                }
                return response;
            };
        }""")
    first.get_by_role("button", name="New chat").click()
    second.wait_for_function("window.historyReads === 1")
    first.get_by_role("button", name="Share this chat").click()
    second.wait_for_function("window.historyReads === 2")
    expect(first.get_by_role("button", name="Withdraw chat")).to_be_visible()
    expect(second.get_by_text("Sharing is on.", exact=False)).to_have_count(0)
    capture_next_stream(second)
    with second.expect_request("**/api/v1/messages") as rejected:
        if action == "question":
            field.press("Enter")
        else:
            second.get_by_role("button", name="Summary", exact=True).click()
            second.get_by_role("button", name="Generate summary").click()
    frames = stream_events(second)
    assert frames[-1]["event"] == "error"
    assert frames[-1]["code"] == "review_changed"
    assert rejected.value.post_data_json["expected_full"] is False
    expect(second.get_by_role("alert")).to_contain_text("Sharing changed")
    expect(second.get_by_role("button", name="Withdraw chat")).to_be_enabled()
    second.evaluate("window.resumeHistory()")
    expect(field).to_have_value("Discuss ALPHA")
    assert model_server.answer_requests == 0
    assert not model_server.summary_inputs
    with second.expect_request("**/api/v1/messages") as confirmed:
        send.click()
    assert confirmed.value.post_data_json["expected_full"] is True
    expect(second.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_lost_sharing_response_blocks_generation_until_reconciled(
    browser_page, monkeypatch, model_server
):
    monkeypatch.setattr(main.config, "review_mode", "full")
    page = browser_page
    page.goto(page.url + "v2")
    page.get_by_role("button", name="New chat").click()
    share = page.get_by_role("button", name="Share this chat")
    expect(share).to_be_enabled()
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    page.get_by_role("button", name="Summary", exact=True).click()
    send = page.get_by_role("button", name="Send")
    summary = page.get_by_role("button", name="Generate summary")
    held = []
    page.route("**/api/v1/conversations/*/review", lambda route: held.append(route))
    with page.expect_request("**/api/v1/conversations/*/review"):
        share.click()
    assert held[0].fetch().status == 204
    expect(send).to_be_disabled()
    expect(summary).to_be_disabled()
    page.route("**/api/v1/conversations/*", lambda route: route.abort(), times=1)
    held[0].abort()
    retry = page.get_by_role("button", name="Retry")
    expect(retry).to_be_visible()
    expect(send).to_be_disabled()
    expect(summary).to_be_disabled()
    field.press("Enter")
    retry.click()
    expect(page.get_by_role("button", name="Withdraw chat")).to_be_enabled()
    expect(field).to_have_value("Discuss ALPHA")
    expect(summary).to_be_enabled()
    assert model_server.answer_requests == 0
    with page.expect_request("**/api/v1/messages") as confirmed:
        send.click()
    assert confirmed.value.post_data_json["expected_full"] is True
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_stop_keeps_draft_and_discards_late_answer(browser_page, model_server):
    main.config.candidate.profile.architecture_panel = True
    page = browser_page
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    page.locator("summary").filter(has_text="How it works").click()
    report = page.get_by_role("region", name="Your request")
    model_server.pause_next_answer = True
    try:
        field.fill("Discuss ALPHA")
        with page.expect_request("**/api/v1/messages"):
            field.press("Enter")
        assert model_server.started.wait(timeout=5)
        expect(page.get_by_role("status")).to_contain_text("Generating", timeout=2000)
        expect(report).to_contain_text("Answer generation")
        expect(report).not_to_contain_text("Save turn")
        page.get_by_role("button", name="Stop answer").click()
        expect(field).to_have_value("Discuss ALPHA")
        expect(page.get_by_role("button", name="Stop answer")).to_have_count(0)
        expect(report).to_contain_text("Cancelled", timeout=1500)
        expect(report).not_to_contain_text("In progress")
    finally:
        model_server.release.set()
    field.fill("Discuss BETA")
    field.press("Enter")
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()
    expect(report).not_to_contain_text("Cancelled")
    expect(report).to_contain_text("Save turn")
    page.reload()
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_have_count(0)
    expect(page.get_by_text("Topics: BETA", exact=True)).to_be_visible()


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_v2_stop_after_commit_reconciles_history(browser_page, model_server):
    page = browser_page
    page.goto(page.url + "v2")
    # Keep the last frames in transit after the real server has committed.
    page.evaluate("""() => {
        const original = window.fetch;
        window.fetch = async (...args) => {
            const response = await original(...args);
            if (!response.url.endsWith("/api/v1/messages")) return response;
            const lines = (await response.text()).split("\\n");
            const stream = new ReadableStream({
                start(controller) {
                    const prefix = lines.slice(0, 2).join("\\n") + "\\n";
                    controller.enqueue(new TextEncoder().encode(prefix));
                    args[1].signal.addEventListener("abort", () => controller.error(new Error("aborted")));
                }
            });
            return new Response(stream, {headers: response.headers});
        };
    }""")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    page.get_by_role("button", name="Stop answer").click()
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible(timeout=2500)
    expect(field).to_have_value("")
    assert model_server.answer_requests == 1


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("width", [320, 1280])
def test_v2_architecture_is_local_and_tracks_only_the_current_turn(
    browser_page, model_server, width
):
    main.config.candidate.profile.architecture_panel = True
    main.config.monitoring_destination = "off"
    page = browser_page
    page.set_viewport_size({"width": width, "height": 800})
    page.emulate_media(reduced_motion="reduce")
    writes = []

    def record_write(req):
        if req.method == "POST":
            writes.append(req.method)

    page.on("request", record_write)
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    toggle = page.locator("summary").filter(has_text="How it works")
    toggle.focus()
    toggle.press("Enter")
    flows = page.get_by_role("combobox", name="Illustrative example")
    expect(flows).to_be_visible()
    page.keyboard.press("Tab")
    expect(flows).to_be_focused()
    flows.select_option("skills")
    expect(page.get_by_text("Display the skill card", exact=False)).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    toggle.press("Space")
    expect(flows).to_be_hidden()
    expect(field).to_have_value("Discuss ALPHA")
    assert not writes
    toggle.press("Enter")
    field.press("Enter")
    report = page.get_by_role("region", name="Your request")
    expect(report).to_contain_text("Chroma search")
    expect(report).to_contain_text("Save turn")
    expect(report).not_to_contain_text("ALPHA")
    assert model_server.answer_requests == 1
    page.get_by_role("button", name="Summary", exact=True).click()
    field.fill("Keep my draft")
    page.get_by_role("button", name="Generate summary").click()
    expect(report).to_contain_text("Skipped")
    expect(report).to_contain_text("Full document summary")
    expect(report).not_to_contain_text("Answer generation")
    expect(field).to_have_value("Keep my draft")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="New chat").click()
    expect(field).to_have_value("")
    expect(report).to_have_count(0)
    page.get_by_role("button", name="Chat history").click()
    page.get_by_role("dialog").get_by_role(
        "button", name="Discuss ALPHA", exact=True
    ).click()
    expect(field).to_have_value("Keep my draft")
    expect(report).to_have_count(0)
    delete_current(page)
    expect(report).to_have_count(0)


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
@pytest.mark.parametrize("preview", [False, True])
def test_browser_shows_generation_quota_and_preserves_draft(browser_page, preview):
    page = browser_page
    main.config.rate_limit.burst_limit = 1
    main.config.rate_limit.requests_per_minute = 1
    if preview:
        page.goto(page.url + "v2")
    field = page.get_by_role("textbox") if preview else page.locator("#chat-query")
    field.fill("Discuss ALPHA")
    assert page.request.post(page.url.split("/v2")[0].rstrip("/") + "/summary").ok
    field.press("Enter")
    notice = page.get_by_role("alert") if preview else page.locator("#chat-status")
    expect(notice).to_contain_text("Try again in", timeout=2500)
    expect(field).to_have_value("Discuss ALPHA")


@pytest.mark.browser
@pytest.mark.usefixtures("preview_app")
def test_background_quota_notice_stays_with_rejected_draft(browser_page):
    page = browser_page
    page.goto(page.url + "v2")
    field = page.get_by_role("textbox")
    field.fill("Discuss ALPHA")
    field.press("Enter")
    expect(page.get_by_text("Topics: ALPHA", exact=True)).to_be_visible()
    held = []
    page.route("**/api/v1/messages", lambda route: held.append(route))
    field.fill("Discuss BETA")
    with page.expect_request("**/api/v1/messages"):
        field.press("Enter")
    page.get_by_role("button", name="New chat", exact=True).click()
    expect(field).to_be_editable()
    field.fill("Separate draft")
    with page.expect_event(
        "requestfinished", predicate=lambda req: req.url.endswith("/api/v1/messages")
    ):
        held[0].fulfill(
            status=429,
            headers={"Retry-After": "17"},
            json={"detail": "Try again in 17 seconds"},
        )
    expect(field).to_have_value("Separate draft")
    expect(page.get_by_text("Try again in 17 seconds")).to_have_count(0)
    open_history(page).get_by_role("button", name="Discuss ALPHA", exact=True).click()
    expect(page.get_by_role("alert")).to_contain_text("Try again in 17 seconds")
    expect(field).to_have_value("Discuss BETA")
