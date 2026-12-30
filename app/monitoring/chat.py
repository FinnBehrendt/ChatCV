"""Select the allowed fields for completed HTTP chat request reports."""

import asyncio
import hashlib
import json
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from typing import Any, Literal, Protocol
from uuid import uuid4

from langchain_core.documents import Document
from langsmith import tracing_context
from starlette._utils import get_route_path
from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import AppConfig, render_chat_system_prompt
from app.utils.logging_config import main_logger

Outcome = Literal[
    "completed",
    "fallback",
    "validation_error",
    "rejected",
    "expired",
    "busy",
    "capacity",
    "reset",
    "aborted",
    "error",
]
SelectionReason = Literal[
    "selected",
    "sampled_out",
    "follow_up",
    "project_context",
    "summary",
    "ineligible_outcome",
]


@dataclass(frozen=True)
class Evidence:
    position: int
    text: str
    source: str | None


@dataclass(frozen=True)
class ChatContent:
    question: str
    answer: str
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class ChatVersions:
    chat_model: str
    embedding_model: str
    rag_config_fingerprint: str

    @classmethod
    def from_settings(cls, settings: AppConfig) -> "ChatVersions":
        # Fingerprint RAG settings without including endpoints, paths or credentials.
        template = getattr(settings, "chat_system_prompt", None)
        rag_settings = (
            settings.llm.provider,
            settings.llm.model,
            settings.llm.temperature,
            settings.embedding.provider,
            settings.embedding.model,
            settings.embedding.chunk_size,
            settings.embedding.chunk_overlap,
            settings.vectorstore.retrieval_k,
            (
                render_chat_system_prompt(template, settings.candidate.name)
                if template is not None
                else None
            ),
        )
        fingerprint = hashlib.sha256(json.dumps(rag_settings).encode()).hexdigest()
        return cls(settings.llm.model, settings.embedding.model, fingerprint)


@dataclass(frozen=True)
class ChatReport:
    request_id: str
    started_at: datetime
    latency_ms: float
    outcome: Outcome
    selected: bool
    selection_reason: SelectionReason
    versions: ChatVersions
    company: str | None
    content: ChatContent | None


class ChatReportReceiver(Protocol):
    """Accept an allowlisted report. Implementations should return promptly."""

    def receive(self, report: ChatReport) -> None: ...


class DisabledChatReportReceiver:
    def receive(self, report: ChatReport) -> None:
        pass


disabled_receiver = DisabledChatReportReceiver()


def _select_content(question: str, result: dict[str, Any]) -> ChatContent:
    evidence = []
    for position, document in enumerate(result["sources"], start=1):
        if isinstance(document, Document):
            source = document.metadata.get("source")
            evidence.append(
                Evidence(
                    position,
                    document.page_content,
                    source if source in ("cv", "about_me") else None,
                )
            )
    return ChatContent(question, result["answer"]["answer"], tuple(evidence))


class ChatObservation:
    """Request-local state shared with the route until the HTTP outcome is known."""

    def __init__(self, request_id: str) -> None:
        self.started_at = datetime.now(UTC)
        self.started = monotonic()
        self.response_finished_at: float | None = None
        self.request_id = request_id
        self.company: str | None = None
        self.outcome: Outcome | None = None
        self.summary = False
        self.project_context = False
        self.content: Callable[[], ChatContent] | None = None

    def record_result(
        self,
        *,
        first_turn: bool,
        question: str,
        result: dict[str, Any],
        project_context: bool = False
    ) -> None:
        if result.get("completed") is not True:
            self.outcome = "fallback"
            return
        self.outcome = "completed"
        self.project_context = project_context
        if first_turn and not project_context:
            self.content = lambda: _select_content(question, result)

    def report(self, outcome: Outcome, settings: AppConfig) -> ChatReport:
        ended_at = self.response_finished_at
        latency_ms = (
            (monotonic() if ended_at is None else ended_at) - self.started
        ) * 1000
        reason: SelectionReason
        content = None
        if outcome != "completed":
            reason = "ineligible_outcome"
        elif self.summary:
            reason = "summary"
        elif self.project_context:
            reason = "project_context"
        elif self.content is None:
            reason = "follow_up"
        elif not _sample(settings.monitoring_sample_percent):
            reason = "sampled_out"
        else:
            content = self.content()
            reason = "selected"
        return ChatReport(
            request_id=self.request_id,
            started_at=self.started_at,
            latency_ms=latency_ms,
            outcome=outcome,
            selected=reason == "selected",
            selection_reason=reason,
            versions=ChatVersions.from_settings(settings),
            company=self.company,
            content=content,
        )


def _sample(percent: int) -> bool:
    return percent == 100 or (percent > 0 and secrets.randbelow(100) < percent)


def _http_outcome(status: int, conversation_status: bytes | None) -> Outcome:
    if conversation_status == b"expired":
        return "expired"
    if conversation_status == b"busy":
        return "busy"
    if conversation_status == b"capacity":
        return "capacity"
    if status == 422:
        return "validation_error"
    return "error" if status >= 500 else "rejected"


class ChatMonitoringMiddleware:
    def __init__(self, app: ASGIApp, *, settings: Callable[[], AppConfig]) -> None:
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        settings = self.settings()
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        chat_request = scope["method"] == "POST" and get_route_path(scope) in {
            "/chat",
            "/api/v1/messages",
        }
        if chat_request:
            request_id = str(uuid4())
            scope.setdefault("state", {})["request_id"] = request_id
            original_send = send

            async def with_request_id(message: Message) -> None:
                if message["type"] == "http.response.start":
                    MutableHeaders(scope=message)["X-Request-ID"] = request_id
                await original_send(message)

            send = with_request_id

        if not settings.monitoring_enabled:
            await self.app(scope, receive, send)
            return

        # Context variables propagate to Starlette's worker threads and LangChain
        # runnables. Clear any inherited parent as well as environment-driven tracing.
        with tracing_context(enabled=False, parent=False):
            receiver = getattr(
                scope["app"].state, "chat_report_receiver", disabled_receiver
            )
            if receiver is disabled_receiver or not chat_request:
                await self.app(scope, receive, send)
                return
            await self._observe(scope, receive, send, settings, receiver)

    async def _observe(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        settings: AppConfig,
        receiver: ChatReportReceiver,
    ) -> None:
        observation = ChatObservation(scope["state"]["request_id"])
        scope.setdefault("state", {})["chat_observation"] = observation
        status = 500
        conversation_status = None
        response_finished = False
        interrupted = False
        failed = False

        async def watch_receive() -> Message:
            nonlocal interrupted
            message = await receive()
            if message["type"] == "http.disconnect" and not response_finished:
                interrupted = True
            return message

        async def watch_send(message: Message) -> None:
            nonlocal status, conversation_status, response_finished, interrupted
            try:
                await send(message)
            except OSError:
                interrupted = True
                raise
            if message["type"] == "http.response.start":
                status = message["status"]
                conversation_status = dict(message.get("headers", [])).get(
                    b"x-conversation-status"
                )
            elif message["type"] == "http.response.body" and not message.get(
                "more_body"
            ):
                response_finished = True
                observation.response_finished_at = monotonic()

        try:
            await self.app(scope, watch_receive, watch_send)
        except (asyncio.CancelledError, ClientDisconnect):
            interrupted = True
            raise
        except Exception:
            failed = True
            raise
        finally:
            if interrupted:
                outcome: Outcome = "aborted"
            elif failed or not response_finished:
                outcome = "error"
            elif observation.outcome is not None and (
                200 <= status < 300
                or status == 409
                and observation.outcome == "reset"
                or status == 502
                and observation.outcome == "fallback"
            ):
                outcome = observation.outcome
            else:
                outcome = _http_outcome(status, conversation_status)
            try:
                receiver.receive(observation.report(outcome, settings))
            except Exception:  # noqa: BLE001
                # The receiver may fail with an exception containing request details.
                main_logger.warning("Chat monitoring recording failed")
