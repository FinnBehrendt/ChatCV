"""
ChatCV - Interactive Resume Assistant

A FastAPI application that transforms static resumes into intelligent,
conversational experiences using RAG (Retrieval-Augmented Generation).
"""

import asyncio
import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routes import router as chat_router
from app.config import PublicProfile, config
from app.deployment import require_single_worker
from app.modules.conversations import ConversationStore, application_store
from app.monitoring.chat import ChatMonitoringMiddleware, disabled_receiver
from app.monitoring.export import ChatReportExporter
from app.utils.logging_config import main_logger

# Initialize logging
logger = main_logger

app = FastAPI(
    title="ChatCV-OSS",
    description="Interactive Resume Assistant powered by AI",
    version="1.0.0",
    docs_url="/docs" if config.environment == "development" else None,
    redoc_url="/redoc" if config.environment == "development" else None,
)

logger.info("ChatCV application starting up")

app.include_router(chat_router)
app.add_middleware(ChatMonitoringMiddleware, settings=lambda: config)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")
preview = Path("frontend/dist")
preview_assets = preview / "assets"
assets_mounted = preview_assets.is_dir()
if assets_mounted:
    app.mount(
        "/v2/assets", StaticFiles(directory=preview_assets), name="preview-assets"
    )


def preview_ready(index: Path) -> bool:
    """Check Vite's entry files even if a partial build left stale assets."""
    if not assets_mounted:
        return False
    try:
        html = index.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    files = re.findall(r'(?:src|href)="/v2/assets/([^"]+)"', html)
    return any(name.endswith(".js") for name in files) and all(
        (preview_assets / name).is_file() for name in files
    )


@app.get("/v2", include_in_schema=False)
@app.get("/v2/", include_in_schema=False)
def profile_preview() -> FileResponse:
    index_file = preview / "index.html"
    if not preview_ready(index_file):
        raise HTTPException(
            status_code=503, detail="Profile preview has not been built"
        )
    return FileResponse(index_file)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """
    Serve the main chat interface.

    Args:
        request: FastAPI request object

    Returns:
        HTMLResponse: Rendered chat.html template with candidate information
    """
    logger.debug("Serving main chat interface")
    return templates.TemplateResponse(
        "chat.html",
        {
            "request": request,
            "candidate_name": config.candidate.name,
            "candidate_email": config.candidate.email,
            "candidate_linkedin": config.candidate.linkedin,
            "candidate_github": config.candidate.github,
            "cv_path": "/resume",
            "conversation_max_turns": config.conversation_max_turns,
            "job_matching_enabled": config.job_matching_enabled,
        },
    )


@app.get("/api/v1/profile")
def public_profile() -> PublicProfile:
    candidate = config.candidate
    profile = candidate.profile
    hidden = {"overview", "projects"}.difference(profile.actions)
    if "projects" in hidden:
        hidden.add("project_options")
    return PublicProfile(name=candidate.name, **profile.model_dump(exclude=hidden))


@app.get("/resume", response_class=FileResponse)
def download_resume() -> FileResponse:
    """Publicly serve only the configured resume, never a user-selected path."""
    resume = Path(config.data.cv_path)
    if not resume.is_file():
        raise HTTPException(status_code=404, detail="Resume not found")
    return FileResponse(resume, media_type="application/pdf", filename="CV.pdf")


@app.get("/health")
async def health_check() -> dict[str, str]:
    """
    Health check endpoint for monitoring and load balancers.

    Returns:
        Dict[str, str]: Status and service information
    """
    return {"status": "healthy", "service": "ChatCV-OSS"}


async def cleanup_conversations(store: ConversationStore) -> None:
    while True:
        await asyncio.sleep(60)
        try:
            await asyncio.to_thread(store.cleanup)
        except Exception:
            logger.exception("Conversation cleanup failed")


@app.on_event("startup")
async def startup_event() -> None:
    """Handle application startup tasks."""
    require_single_worker()
    if config.monitoring_enabled:
        if config.logging.analytics_enabled or any(
            os.getenv(f"{namespace}_{flag}", "").lower() == "true"
            for namespace in ("LANGSMITH", "LANGCHAIN")
            for flag in ("TRACING", "TRACING_V2")
        ):
            logger.warning(
                "Live monitoring overrides LangSmith tracing and local chat content analytics"
            )
        if getattr(app.state, "chat_report_receiver", None) is None:
            tracking_uri = config.monitoring_mlflow_tracking_uri.strip()
            if not tracking_uri:
                raise ValueError(
                    "Set MONITORING_MLFLOW_TRACKING_URI when MONITORING_DESTINATION=mlflow"
                )
            from app.monitoring.mlflow import MlflowChatTraceSink

            exporter = ChatReportExporter(MlflowChatTraceSink(tracking_uri))
            app.state.chat_report_receiver = exporter
            app.state.chat_report_exporter = exporter
    store = application_store(app)
    app.state.conversation_cleanup = asyncio.create_task(cleanup_conversations(store))
    logger.info("ChatCV application startup completed")


@app.on_event("shutdown")
async def shutdown_event() -> None:
    """Handle application shutdown tasks."""
    cleanup = getattr(app.state, "conversation_cleanup", None)
    if cleanup:
        cleanup.cancel()
        await asyncio.gather(cleanup, return_exceptions=True)
        app.state.conversation_cleanup = None
    store = getattr(app.state, "conversations", None)
    if store is not None:
        await asyncio.to_thread(store.close)
        app.state.conversations = None
    exporter = getattr(app.state, "chat_report_exporter", None)
    if exporter is not None:
        app.state.chat_report_receiver = disabled_receiver
        app.state.chat_report_exporter = None
        await asyncio.to_thread(exporter.close)
        app.state.chat_report_receiver = None
    logger.info("ChatCV application shutting down")
