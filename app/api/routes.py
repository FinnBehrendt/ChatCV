import asyncio
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from functools import partial
from threading import Lock
from typing import Annotated, Any
from uuid import uuid4

import anyio
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from app.auth.auth import (
    authenticate_with_code,
    get_current_user,
    get_user_info,
    is_auth_enabled,
    logout_user,
    require_auth,
)
from app.config import config
from app.modules.conversations import (
    Conversation,
    ConversationBusy,
    ConversationCapacity,
    ConversationExpired,
    ConversationReset,
    ConversationStore,
    DuplicateMessage,
    ReviewChanged,
    digest,
    get_conversation_store,
)
from app.modules.guardrails import QueryRejected, QueryValidator
from app.modules.job_matching import (
    analyze_job_match,
    process_job_description,
)
from app.modules.messages import Question, ReviewStatus, Summary, Turn
from app.modules.progress import Stage, Status, report, reporter
from app.modules.rag_pipeline import get_chat_completion
from app.modules.summary_pipeline import get_auto_summary
from app.monitoring.chat import ChatObservation, http_outcome
from app.rate_limit import GenerationLimiter
from app.utils.analytics import AdvancedAnalytics, log_login_event
from app.utils.logging_config import api_logger

router = APIRouter()
advanced_analytics = AdvancedAnalytics()


def _expired_conversation_error(*, forget_visitor: bool = False) -> HTTPException:
    headers = {"X-Conversation-Status": "expired"}
    if forget_visitor:
        response = Response()
        response.delete_cookie("visitor_session")
        headers["Set-Cookie"] = response.headers["set-cookie"]
    return HTTPException(
        status_code=409,
        detail="Conversation expired after inactivity. Review and resubmit your question.",
        headers=headers,
    )


def _conversation_capacity_error() -> HTTPException:
    return HTTPException(
        status_code=503,
        detail="Conversation capacity is temporarily full. Please try again later.",
        headers={"X-Conversation-Status": "capacity", "Retry-After": "60"},
    )


def _session(request: Request) -> str | None:
    return request.cookies.get("session_token") if is_auth_enabled() else None


def _owner(request: Request) -> str | None:
    try:
        return get_conversation_store(request).visitor(
            request.cookies.get("visitor_session"), _session(request)
        )
    except ConversationExpired as error:
        raise _expired_conversation_error(forget_visitor=True) from error


def _end_visit(request: Request, response: Response, store: ConversationStore) -> None:
    token = request.cookies.get("session_token")
    if token:
        logout_user(token, store)
    try:
        visitor = store.visitor(request.cookies.get("visitor_session"), None)
        if visitor:
            store.forget(visitor)
    except ConversationExpired:
        pass
    response.delete_cookie("visitor_session")


@router.post("/auth/login")
async def login(
    request: Request,
    response: Response,
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
    invite_code: str = Body(..., embed=True),
):
    """
    Authenticate user with an invite code.

    Sets a secure session cookie upon successful authentication.
    Logs login events and starts a chat session for analytics.
    """
    session_token = authenticate_with_code(invite_code, conversations)
    user_info = get_user_info(invite_code)

    if not session_token:
        log_login_event(invite_code, user_info.get("company", "Unknown"), False)
        api_logger.warning("Login failed: invalid invite code")
        raise HTTPException(status_code=401, detail="Invalid invite code")

    _end_visit(request, response, conversations)

    log_login_event(invite_code, user_info.get("company", "Unknown"), True)
    api_logger.info(
        "Successful login for company: %s", user_info.get("company", "Unknown")
    )

    # Start chat session in LangSmith
    advanced_analytics.start_chat_session(
        digest(session_token), invite_code, user_info.get("company", "Unknown")
    )

    # Set secure cookie using config settings
    from app.config import config

    # For local development (localhost/127.0.0.1), force secure_cookies to False
    host = request.headers.get("host", "").lower()
    is_local = "localhost" in host or "127.0.0.1" in host
    secure_cookies = config.security.secure_cookies and not is_local

    api_logger.debug("Setting session cookie (secure=%s)", secure_cookies)

    response.set_cookie(
        key="session_token",
        value=session_token,
        httponly=True,
        secure=secure_cookies,
        samesite="lax",
        max_age=config.security.session_timeout_hours * 60 * 60,
    )

    return {
        "success": True,
        "message": "Authentication successful",
        "user": {"company": user_info.get("company", "Unknown"), "code": invite_code},
    }


@router.post("/auth/logout")
async def logout(
    request: Request,
    response: Response,
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
):
    """
    Log out the current user by deleting the session cookie.

    Ends the chat session in LangSmith and logs the logout event.
    """
    _end_visit(request, response, conversations)
    session_token = request.cookies.get("session_token")
    if session_token:
        # End chat session in LangSmith
        advanced_analytics.end_chat_session(digest(session_token))

        api_logger.info("User logged out")
    else:
        api_logger.info("Logout attempted with no active session token found.")

    response.delete_cookie("session_token")
    return {"success": True, "message": "Logged out successfully"}


@router.get("/auth/status")
async def auth_status(request: Request):
    """
    Check the authentication status of the current user.
    Returns user information if authenticated, or anonymous status if auth is disabled.
    """
    # If authentication is disabled, return anonymous status
    if not is_auth_enabled():
        api_logger.debug("Auth status: authentication disabled")
        return {
            "authenticated": False,
            "auth_enabled": False,
            "user": {"company": "Anonymous User", "code": "anonymous"},
        }

    user_code = get_current_user(request)
    if user_code:
        user_info = get_user_info(user_code)
        api_logger.debug("Authentication status checked: user authenticated")
        return {
            "authenticated": True,
            "auth_enabled": True,
            "user": {"company": user_info.get("company", "Unknown"), "code": user_code},
        }
    api_logger.debug("Authentication status checked: user not authenticated")
    return {"authenticated": False, "auth_enabled": True}


@router.get("/chat/conversation")
async def read_conversation(
    request: Request,
    response: Response,
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
    user_code: str = Depends(require_auth),
) -> dict[str, list[dict[str, str]]]:
    """Return only the current visitor's completed conversation turns."""
    response.headers["Cache-Control"] = "no-store"
    try:
        messages = conversations.read(_owner(request))
    except ConversationExpired:
        messages = []
        response.headers["X-Conversation-Status"] = "expired"
    return {
        "messages": [
            {
                "role": "user" if message.type == "human" else "assistant",
                "content": str(message.content),
            }
            for message in messages
        ]
    }


@router.post("/chat/conversation", status_code=204)
async def prepare_conversation(
    request: Request,
    response: Response,
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
    user_code: str = Depends(require_auth),
) -> None:
    """Establish visitor ownership before a potentially long first generation."""
    _open_conversation(request, response, conversations)


def _open_conversation(
    request: Request, response: Response, conversations: ConversationStore
) -> Conversation:
    visitor = _owner(request)
    try:
        visitor_id, conversation = conversations.open(visitor, _session(request))
        conversation.prepare()
    except ConversationCapacity as error:
        raise _conversation_capacity_error() from error
    except ConversationExpired as error:
        raise _expired_conversation_error(
            forget_visitor=not conversations.has_chats(visitor)
        ) from error
    _set_visitor_cookie(request, response, visitor_id)
    return conversation


@router.delete("/chat/conversation", status_code=204)
async def clear_conversation(
    request: Request,
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
    user_code: str = Depends(require_auth),
) -> Response:
    """Reset only the current visitor's conversation, keeping authentication."""
    response = Response(status_code=204)
    if not conversations.clear(_owner(request), current_only=True):
        response.delete_cookie("visitor_session")
    return response


async def _identify_chat_user(
    request: Request, user_code: str = Depends(require_auth)
) -> str:
    # Dependencies can authenticate before FastAPI rejects invalid body fields.
    observation: ChatObservation | None = getattr(
        request.state, "chat_observation", None
    )
    if observation is not None and user_code != "anonymous":
        company = get_user_info(user_code).get("company")
        if isinstance(company, str) and company:
            observation.company = company
    return user_code


class QuotaExceeded(BaseModel):
    detail: str


_limiter_lock = Lock()
_LIMIT_RESPONSE: dict[int | str, dict[str, Any]] = {
    429: {
        "model": QuotaExceeded,
        "description": "Generation quota exhausted. Retry after the indicated seconds.",
        "headers": {"Retry-After": {"schema": {"type": "integer", "minimum": 1}}},
    }
}


def _admit_generation(
    request: Request, user_code: str, text: str | None = None
) -> None:
    if text is not None and len(text) > config.security.max_query_length:
        raise HTTPException(
            422,
            f"Query too long. Maximum {config.security.max_query_length} characters allowed.",
        )
    if not config.rate_limit.enabled:
        return

    # Auth has resolved the invite. Session rotation must not renew this budget.
    if is_auth_enabled():
        key = "invite:" + digest(user_code)
    else:
        peer = request.client.host if request.client else "unknown"
        key = "peer:" + digest(peer)
    with _limiter_lock:
        limiter = getattr(request.app.state, "generation_limiter", None)
        if limiter is None:
            limiter = GenerationLimiter(config.rate_limit)
            request.app.state.generation_limiter = limiter
    delay = limiter.retry_after(key)
    if delay:
        unit = "second" if delay == 1 else "seconds"
        raise HTTPException(
            429,
            f"Too many requests. Try again in {delay} {unit}.",
            headers={"Retry-After": str(delay), "Cache-Control": "no-store"},
        )


@router.post("/chat", responses=_LIMIT_RESPONSE)
async def chat(
    request: Request,
    response: Response,
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
    query: str = Body(..., embed=True),
    user_code: str = Depends(_identify_chat_user),
):
    """
    Handle chat queries from authenticated users.

    Processes the query, logs interaction details, and returns the chat completion result.
    """
    _admit_generation(request, user_code, query)
    conversation = _open_conversation(request, response, conversations)
    return await _generate(
        request,
        user_code,
        conversation,
        query,
        request_id=getattr(request.state, "request_id", None),
    )


async def _inference(request: Request, function: Any, *args: Any, **kwargs: Any) -> Any:
    if getattr(request.state, "streaming", False):
        return await anyio.to_thread.run_sync(
            partial(function, *args, **kwargs), abandon_on_cancel=True
        )
    return await run_in_threadpool(function, *args, **kwargs)


async def _generate(
    request: Request,
    user_code: str,
    conversation: Conversation,
    query: str,
    question: Question | Summary | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    user_info = get_user_info(user_code)
    company = user_info.get("company", "Unknown")
    session_token = request.cookies.get("session_token")
    observation: ChatObservation | None = getattr(
        request.state, "chat_observation", None
    )

    api_logger.info(
        "Received chat query from %s, query length: %d", company, len(query)
    )

    # Prepare user metadata for LangSmith
    user_metadata = {"company": company}

    # Measure response time
    start_time = time.time()

    # Admission belongs before threadpool scheduling, not inside the worker.
    generation = None
    try:
        generation = conversation.reserve_generation(
            question.client_message_id if question else None,
            expected_full=question.expected_full if question else None,
        )
        if getattr(request.state, "streaming", False) and request_id:

            def cancel() -> None:
                if not generation.finish():
                    return
                if observation is not None:
                    observation.outcome = "aborted"
                request.state.cancel_stream()

            conversation.store.streams[conversation.id, request_id] = cancel
        if isinstance(question, Summary):
            with generation.running():
                report("retrieval", "skipped")
                report("summary", "active")
                summary_data = await _inference(
                    request,
                    get_auto_summary,
                    question.style,
                    user_metadata=user_metadata,
                )
                content = summary_data.get("summary_md")
                if (
                    "error" in summary_data
                    or not isinstance(content, str)
                    or not content.strip()
                ):
                    raise HTTPException(502, "Summary unavailable")
                validator = QueryValidator(config, api_logger)
                content = await _inference(
                    request, validator.validate_response_output, content
                )
                turn = Turn(
                    type="summary",
                    request_id=request_id or str(uuid4()),
                    client_message_id=question.client_message_id,
                    question=query,
                    text=content,
                    sources=[],
                )
                report("summary", "completed")
                report("history", "active")
                generation.commit(conversation, query, turn)
                report("history", "completed")
                if observation is not None:
                    observation.outcome = "completed"
                    observation.summary = True
                return {"completed": True, "turn": turn}
        result = await _inference(
            request,
            get_chat_completion,
            query,
            user_metadata=user_metadata,
            conversation=conversation,
            generation=generation,
            question=question,
            request_id=request_id,
        )
    except ReviewChanged as error:
        raise HTTPException(
            409,
            "Review settings changed",
            headers={"X-Conversation-Status": "review_changed"},
        ) from error
    except DuplicateMessage as error:
        raise HTTPException(
            409,
            "Message already submitted",
            headers={"X-Conversation-Status": "duplicate"},
        ) from error
    except ConversationBusy as error:
        raise HTTPException(
            status_code=409,
            detail="Conversation is busy. Please wait for the current answer.",
            headers={"X-Conversation-Status": "busy"},
        ) from error
    except ConversationExpired as error:
        raise _expired_conversation_error(
            forget_visitor=question is None
            and not conversation.store.has_chats(request.cookies.get("visitor_session"))
        ) from error
    except ConversationReset as error:
        if observation is not None:
            observation.outcome = "reset"
        raise HTTPException(
            status_code=409, detail="Conversation was reset; answer discarded."
        ) from error
    finally:
        if getattr(request.state, "streaming", False):
            if request_id:
                conversation.store.streams.pop((conversation.id, request_id), None)
            if generation is not None:
                generation.finish()
        elif generation is not None:
            generation.cancel_if_not_started()

    response_time = time.time() - start_time

    if observation is not None:
        observation.record_result(
            first_turn=generation.first_turn,
            project_context=bool(question and question.project_id),
            question=query,
            result=result,
        )
    # Optional analytics must not prevent delivery of a successful chat response.
    if not config.monitoring_enabled:
        try:
            response_text = ""
            sources = result.get("sources", [])
            if result.get("answer") and result["answer"].get("answer"):
                response_text = result["answer"]["answer"]
            elif result.get("answer"):
                response_text = str(result["answer"])

            advanced_analytics.log_chat_interaction_advanced(
                user_code=user_code,
                company=company,
                query=query,
                response=response_text,
                response_time=response_time,
                sources=sources,
                session_token=digest(session_token) if session_token else "",
                metadata={"llm_model": "gpt-4o-mini", "pipeline": "RAG"},
            )
        except Exception:
            api_logger.warning(
                "Analytics recording failed; returning chat response", exc_info=True
            )

    api_logger.info(f"Chat response generated for {company} in {response_time:.2f}s")
    return result


@router.post("/summary", responses=_LIMIT_RESPONSE)
async def summary(
    request: Request,
    style: str = Query("bullet", max_length=64),
    user_code: str = Depends(require_auth),
):
    """
    Generate a summary in the specified style for authenticated users.

    Logs summary generation details and returns the summary result.
    """
    _admit_generation(request, user_code)
    user_info = get_user_info(user_code)
    company = user_info.get("company", "Unknown")

    api_logger.info("Summary request received from %s, style: %s", company, style)

    # Prepare user metadata for LangSmith
    user_metadata = {"company": company}

    result = await run_in_threadpool(
        get_auto_summary, style, user_metadata=user_metadata
    )

    summary_text = result.get("summary_md", "")

    # Advanced logging
    advanced_analytics.log_summary_request_advanced(
        user_code=user_code,
        company=company,
        style=style,
        summary_text=summary_text,
        metadata={"llm_model": "gpt-4o-mini", "pipeline": "Summarization"},
    )

    api_logger.info(
        f"Summary generated for {company}, length: {len(summary_text)} characters"
    )
    return result


@router.post("/job-match", responses=_LIMIT_RESPONSE)
async def job_match_endpoint(request: Request, user_code: str = Depends(require_auth)):
    """
    Perform job description matching analysis for authenticated users.

    Accepts JSON with text input, processes the job description,
    performs analysis, and returns the matching results.
    """
    if not config.job_matching_enabled:
        raise HTTPException(403, "Job matching disabled")
    try:
        body = await request.json()
    except ValueError as error:
        raise HTTPException(400, "Invalid job description") from error
    text_input = body.get("text") if isinstance(body, dict) else None
    if (
        not isinstance(text_input, str)
        or len(text_input) > config.security.max_job_text_length
    ):
        raise HTTPException(
            400,
            f"Expected job text up to {config.security.max_job_text_length} characters",
        )
    _admit_generation(request, user_code)
    user_info = get_user_info(user_code)
    company = user_info.get("company", "Unknown")
    session_token = request.cookies.get("session_token")

    try:
        job_description = process_job_description(text=text_input)

        # Prepare user metadata for LangSmith
        user_metadata = {"company": company}

        # Measure response time
        start_time = time.time()

        # Perform job matching analysis
        analysis_result = await run_in_threadpool(
            analyze_job_match, job_description, user_metadata
        )

        response_time = time.time() - start_time

        # Advanced logging
        advanced_analytics.log_job_matching_advanced(
            user_code=user_code,
            company=company,
            job_source=analysis_result.get("job_source", "text_input"),
            analysis_text=analysis_result["analysis"],
            response_time=response_time,
            session_token=digest(session_token) if session_token else "",
            metadata={"llm_model": "gpt-4o-mini", "pipeline": "JobMatching"},
        )

        api_logger.info(
            f"Job matching analysis completed for {company} in {response_time:.2f}s"
        )

        return {
            "analysis": analysis_result["analysis"],
            "source": analysis_result.get("job_source", "text_input"),
            "timestamp": analysis_result.get("match_timestamp"),
            "relevant_sections": analysis_result.get("relevant_sections", []),
        }

    except ValueError as e:
        api_logger.error(f"Job matching validation error for {company}: {e!s}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        api_logger.exception("Job matching processing error")
        raise HTTPException(status_code=500, detail="Job matching analysis failed")


def _set_visitor_cookie(request: Request, response: Response, visitor_id: str) -> None:
    response.set_cookie(
        key="visitor_session",
        value=visitor_id,
        httponly=True,
        samesite="lax",
        secure=config.security.secure_cookies
        and request.url.hostname not in {"localhost", "127.0.0.1", "::1"},
    )


class ConversationInfo(BaseModel):
    id: str


class Transcript(ConversationInfo):
    review: ReviewStatus
    turns: list[Turn]


Store = Annotated[ConversationStore, Depends(get_conversation_store)]


def _visitor(
    request: Request, response: Response, user: str = Depends(require_auth)
) -> str | None:
    if "chat" not in config.candidate.profile.actions:
        raise HTTPException(403, "Chat unavailable")
    response.headers["Cache-Control"] = "no-store"
    return _owner(request)


Visitor = Annotated[str | None, Depends(_visitor)]


@router.post("/api/v1/conversations", status_code=201)
def create_chat(
    request: Request, response: Response, conversations: Store, visitor: Visitor
) -> ConversationInfo:
    try:
        owner, identifier = conversations.create(visitor, _session(request))
    except ConversationExpired as error:
        raise _expired_conversation_error(forget_visitor=True) from error
    except ConversationCapacity as error:
        raise _conversation_capacity_error() from error
    _set_visitor_cookie(request, response, owner)
    return ConversationInfo(id=identifier)


class Preview(ConversationInfo):
    title: str


class History(BaseModel):
    review_mode: str
    chats: list[Preview]
    persistent: bool
    session_hours: int | None
    idle_minutes: int
    retention_hours: int
    max_turns: int


@router.get("/api/v1/history")
def history(conversations: Store, visitor: Visitor) -> History:
    try:
        previews = conversations.previews(visitor)
    except ConversationExpired as error:
        raise _expired_conversation_error(forget_visitor=True) from error
    return History(
        review_mode=config.review_mode,
        chats=[Preview(id=i, title=title) for i, title in previews],
        persistent=conversations.persistent,
        session_hours=(
            config.security.session_timeout_hours if is_auth_enabled() else None
        ),
        idle_minutes=conversations.idle // 60,
        retention_hours=conversations.retention // 3600,
        max_turns=conversations.limit,
    )


@router.get("/api/v1/conversations")
def list_chats(conversations: Store, visitor: Visitor) -> list[ConversationInfo]:
    try:
        return [ConversationInfo(id=i) for i in conversations.identifiers(visitor)]
    except ConversationExpired as error:
        raise _expired_conversation_error(forget_visitor=True) from error


@router.get("/api/v1/conversations/{identifier}")
def read_chat(identifier: str, conversations: Store, visitor: Visitor) -> Transcript:
    try:
        chat = conversations.resolve(visitor, identifier)
        with conversations.lock:
            turns = chat.transcript()
            review = chat.review_status()
    except ConversationExpired as error:
        raise _expired_conversation_error() from error
    except (KeyError, ConversationReset) as error:
        raise HTTPException(404, "Conversation not found") from error
    return Transcript(id=identifier, turns=turns, review=review)


class Sharing(BaseModel, extra="forbid"):
    enabled: bool
    client_message_id: str | None = None


@router.put("/api/v1/conversations/{identifier}/review", status_code=204)
def update_review(
    identifier: str, sharing: Sharing, conversations: Store, visitor: Visitor
) -> None:
    try:
        conversations.resolve(visitor, identifier).share(
            sharing.enabled, sharing.client_message_id
        )
    except ConversationExpired as error:
        raise _expired_conversation_error() from error
    except (KeyError, ConversationReset) as error:
        raise HTTPException(404, "Conversation not found") from error
    except ValueError as error:
        raise HTTPException(409, "Sharing unavailable") from error


@router.delete("/api/v1/conversations/{identifier}", status_code=204)
def delete_chat(
    identifier: str, conversations: Store, visitor: Visitor, response: Response
) -> None:
    try:
        if conversations.delete(visitor, identifier):
            response.delete_cookie("visitor_session")
    except KeyError as error:
        raise HTTPException(404, "Conversation not found") from error
    except ConversationExpired as error:
        raise _expired_conversation_error(forget_visitor=True) from error


@router.delete(
    "/api/v1/conversations/{identifier}/streams/{request_id}", status_code=204
)
async def stop_stream(
    identifier: str, request_id: str, conversations: Store, visitor: Visitor
) -> None:
    try:
        conversation = conversations.resolve(visitor, identifier)
    except (KeyError, ConversationExpired) as error:
        raise HTTPException(404, "Conversation not found") from error
    cancel = conversations.streams.get((conversation.id, request_id))
    if cancel is not None:
        cancel()


async def stage_events(
    answer: Callable[[], Awaitable[Turn]],
) -> AsyncGenerator[str | Turn]:
    # Keep draining while the inference thread runs. A slow reader must never
    # hold the conversation lock or block a worker publishing a transition.
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[Stage, Status] | None] = asyncio.Queue()

    def publish(stage: Stage, status: Status) -> None:
        if not loop.is_closed():
            loop.call_soon_threadsafe(queue.put_nowait, (stage, status))

    async def produce() -> Turn:
        token = reporter.set(publish)
        try:
            return await answer()
        finally:
            reporter.reset(token)
            loop.call_soon(queue.put_nowait, None)

    def event(stage: Stage, status: Status) -> str:
        return (
            json.dumps({"event": "progress", "stage": stage, "status": status}) + "\n"
        )

    task = asyncio.create_task(produce())
    active: Stage = "request"
    try:
        while change := await queue.get():
            stage, status = change
            if status == "active":
                active = stage
            elif status == "completed":
                active = "request"
            yield event(stage, status)
        try:
            turn = await task
        except HTTPException as error:
            aborted = (error.headers or {}).get("X-Conversation-Status") == "aborted"
            outcome: Status = "cancelled" if aborted else "failed"
            if active != "request":
                yield event(active, outcome)
            yield event("request", outcome)
            raise
        yield event("request", "completed")
        yield turn
    finally:
        task.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(task, return_exceptions=True)


class MessageStream(StreamingResponse):
    """Observe disconnects even on ASGI 2.4 while no body is being written."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with anyio.create_task_group() as group:

            async def watch() -> None:
                await self.listen_for_disconnect(receive)
                group.cancel_scope.cancel()

            group.start_soon(watch)
            try:
                await self.stream_response(send)
            finally:
                # Close suspended yields on a failed or cancelled write.
                if isinstance(self.body_iterator, AsyncGenerator):
                    await self.body_iterator.aclose()
                group.cancel_scope.cancel()


STREAM = "application/x-ndjson"


def stream_requested(request: Request) -> bool:
    # Wildcards retain the JSON default. Prefer JSON on an explicit tie.
    weights = {}
    for item in request.headers.getlist("accept"):
        for option in item.lower().split(","):
            media, *params = option.split(";")
            quality = next(
                (p.strip()[2:] for p in params if p.strip().startswith("q=")), "1"
            )
            try:
                weight = float(quality)
            except ValueError:
                continue
            if 0 < weight <= 1:
                weights[media.strip()] = weight
    return weights.get(STREAM, 0) > weights.get("application/json", 0)


@router.post(
    "/api/v1/messages",
    response_model=Turn,
    responses={
        **_LIMIT_RESPONSE,
        200: {"content": {STREAM: {"schema": {"type": "string"}}}},
    },
)
async def post_message(
    request: Request,
    response: Response,
    question: Question | Summary,
    conversations: Store,
    visitor: Visitor,
    user_code: str = Depends(_identify_chat_user),
) -> Turn | StreamingResponse:
    try:
        conversation = conversations.resolve(visitor, question.conversation_id)
    except KeyError as error:
        raise HTTPException(404, "Conversation not found") from error
    except ConversationExpired as error:
        raise _expired_conversation_error(forget_visitor=True) from error
    if (
        isinstance(question, Summary)
        and "summary" not in config.candidate.profile.actions
    ):
        raise HTTPException(403, "Summary disabled")
    query = (
        question.text
        if isinstance(question, Question)
        else "Generate a professional summary"
    )
    if isinstance(question, Question) and question.project_id:
        profile = config.candidate.profile
        name = profile.project_options.get(question.project_id)
        if "projects" not in profile.actions or not name:
            raise HTTPException(422, "Unknown project")
        query = f"Project: {name}\n{query}"
    _admit_generation(
        request, user_code, question.text if isinstance(question, Question) else None
    )
    request_id = getattr(request.state, "request_id", None) or str(uuid4())
    response.headers["X-Request-ID"] = request_id
    response.headers["Vary"] = "Accept"

    async def answer() -> Turn:
        try:
            result = await _generate(
                request, user_code, conversation, query, question, request_id
            )
        except HTTPException:
            raise
        except QueryRejected as error:
            raise HTTPException(422, str(error)) from error
        except Exception as error:
            api_logger.exception("Generation unavailable for request %s", request_id)
            raise HTTPException(502, "Assistant temporarily unavailable") from error
        if not result.get("completed"):
            raise HTTPException(
                502, "Could not answer. Review your question and try again."
            )
        return result["turn"]

    if not stream_requested(request):
        return await answer()

    request.state.streaming = True

    async def events() -> AsyncIterator[str]:
        # A DELETE can arrive while a slow client is receiving progress.
        # The worker replaces this callback on admission without yielding.
        stopped = False
        key = (conversation.id, request_id)

        def stop_before_admission() -> None:
            nonlocal stopped
            stopped = True
            observation = getattr(request.state, "chat_observation", None)
            if observation is not None:
                observation.outcome = "aborted"

        async def run_answer() -> Turn:
            with anyio.CancelScope() as scope:
                request.state.cancel_stream = scope.cancel
                if not stopped:
                    turn = await answer()
            if stopped or scope.cancel_called:
                raise HTTPException(409, headers={"X-Conversation-Status": "aborted"})
            return turn

        conversations.streams[key] = stop_before_admission
        try:
            yield json.dumps({"event": "start", "request_id": request_id}) + "\n"
            stages = request.headers.get("X-ChatCV-Progress") == "stages"
            if stages:
                yield '{"event":"progress","stage":"request","status":"active"}\n'
            else:
                yield '{"event":"progress"}\n'

            # The stage producer starts on a later loop iteration. Keep the
            # early stop handler installed until _generate takes ownership.
            if stages:
                async with aclosing(stage_events(run_answer)) as frames:
                    async for frame in frames:
                        if isinstance(frame, Turn):
                            turn = frame
                        else:
                            yield frame
            else:
                turn = await run_answer()
        except HTTPException as error:
            if (error.headers or {}).get("X-Conversation-Status") == "aborted":
                yield '{"event":"error","status":409,"code":"aborted"}\n'
                return
            status = (error.headers or {}).get("X-Conversation-Status")
            observation = getattr(request.state, "chat_observation", None)
            if observation is not None and observation.outcome is None:
                observation.outcome = http_outcome(
                    error.status_code, status.encode() if status else None
                )
            yield json.dumps(
                {
                    "event": "error",
                    "status": error.status_code,
                    "code": status,
                    "detail": error.detail if error.status_code == 422 else None,
                }
            ) + "\n"
            return
        finally:
            # Also clean up if the stream closes before admission.
            conversations.streams.pop(key, None)
        yield json.dumps(
            {"event": "content", "turn": turn.model_dump(mode="json")}
        ) + "\n"
        yield '{"event":"complete"}\n'

    return MessageStream(
        events(),
        media_type=STREAM,
        headers={
            "Vary": "Accept",
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "X-Request-ID": request_id,
        },
    )
