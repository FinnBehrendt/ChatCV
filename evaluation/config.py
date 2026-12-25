"""Load explicit local benchmark profiles and retain reproducibility metadata."""

import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, Field

from app.config import (
    AppConfig,
    CandidateConfig,
    DataPaths,
    EmbeddingConfig,
    LLMConfig,
    OllamaConfig,
    VectorStoreConfig,
    deep_merge,
)
from evaluation.datasets import ROOT

DEFAULT_PROFILE = Path(__file__).parent / "configs" / "demo-ollama.yml"


class SweepConfig(BaseModel):
    """Validate the Hydra job before merging explicit overrides with base.yml."""

    dataset_id: str | None = Field(None, min_length=1, exclude=True)
    judge_run_id: str | None = Field(None, min_length=1, exclude=True)
    review_cases: tuple[str, ...] = Field((), exclude=True)
    preview: bool = Field(False, strict=True, exclude=True)

    name: str
    llm: LLMConfig
    embedding: EmbeddingConfig
    vectorstore: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    candidate: CandidateConfig = Field(default_factory=CandidateConfig)
    data: DataPaths = Field(default_factory=DataPaths)
    chat_system_prompt: str | None = None


def load_profile(path: Path = DEFAULT_PROFILE) -> tuple[str, AppConfig]:
    return profile_settings(yaml.safe_load(path.read_text()))


def profile_settings(document: dict[str, Any]) -> tuple[str, AppConfig]:
    if not isinstance(document, dict) or not document.get("name"):
        raise ValueError("A benchmark profile needs a name and application settings")
    base = yaml.safe_load((ROOT / "config" / "base.yml").read_text())
    settings = AppConfig(
        _env_file=None,
        **deep_merge(
            base, {key: value for key, value in document.items() if key != "name"}
        ),
    )
    if settings.llm.provider != "ollama" or settings.embedding.provider != "ollama":
        raise ValueError("This local workflow currently supports Ollama profiles")
    endpoint = urlsplit(settings.ollama.endpoint)
    if (
        endpoint.scheme != "http"
        or endpoint.hostname not in {"localhost", "127.0.0.1"}
        or endpoint.username
        or endpoint.password
        or endpoint.query
        or endpoint.fragment
        or endpoint.path not in {"", "/"}
    ):
        raise ValueError("Use a local Ollama HTTP endpoint without credentials")
    cv = Path(settings.data.cv_path)
    settings.data.cv_path = str(cv if cv.is_absolute() else ROOT / cv)
    return str(document["name"]), settings


def execution_configuration(settings: AppConfig) -> dict[str, Any]:
    """Share the configuration recorded for a run and its answer traces."""
    return {
        "resume_sha256": hashlib.sha256(
            Path(settings.data.cv_path).read_bytes()
        ).hexdigest(),
        "candidate": settings.candidate.name,
        "ollama": settings.ollama.model_dump(exclude={"models"}),
        "llm": settings.llm.model_dump(exclude={"base_url"}),
        "embedding": settings.embedding.model_dump(exclude={"base_url"}),
        "vectorstore": settings.vectorstore.model_dump(exclude={"persist_directory"}),
        "chat_system_prompt": (settings.model_extra or {}).get("chat_system_prompt"),
    }


def execution_identity(settings: AppConfig) -> dict[str, Any]:
    paths = sorted((ROOT / "app").rglob("*.py")) + sorted(
        (ROOT / "evaluation").rglob("*.py")
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return {
        **execution_configuration(settings),
        "source_sha256": digest.hexdigest(),
        "lockfile_sha256": hashlib.sha256(
            (ROOT / "pixi.lock").read_bytes()
        ).hexdigest(),
    }
