import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from dotenv import dotenv_values
from dotenv.parser import parse_stream
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode


class LLMConfig(BaseModel):
    """Configuration for the Large Language Model (LLM) settings."""

    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float | None = 0.1
    timeout: int = Field(default=60, gt=0)
    base_url: str | None = None

    @field_validator("temperature", mode="before")
    @classmethod
    def allow_omitted_temperature(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() in {"null", "none"}:
            return None
        return value


class OllamaConfig(BaseModel):
    """Configuration for the Ollama model endpoint and parameters."""

    endpoint: str = "http://localhost:11434"
    models: str = "llama3.2"
    timeout: int = Field(default=120, gt=0)


class EmbeddingConfig(BaseModel):
    """Configuration for embedding model parameters."""

    provider: str = "openai"
    model: str = "text-embedding-3-small"
    base_url: str | None = None
    timeout: int = Field(default=60, gt=0)
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def valid_overlap(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class VectorStoreConfig(BaseModel):
    """Configuration for vector store settings."""

    provider: str = "chroma"
    persist_directory: str = "data/vector_db"
    collection_name: str = "chatcv"
    retrieval_k: int = Field(default=8, gt=0)


class RateLimitConfig(BaseModel):
    """Configuration for rate limiting API requests."""

    enabled: bool = True
    requests_per_minute: int = Field(default=20, gt=0)
    burst_limit: int = Field(default=5, gt=0)
    rate_limit_ms: int = 3000


class SecurityConfig(BaseModel):
    """Configuration for security-related settings."""

    session_timeout_hours: int = 24
    max_query_length: int = 1000
    max_job_text_length: int = 5000
    min_job_text_length: int = 50
    allowed_origins: list[str] = ["*"]
    secure_cookies: bool = True


class LoggingConfig(BaseModel):
    """Configuration for logging behavior and file management."""

    level: str = "INFO"
    file_path: str = "logs/chatcv.log"
    max_file_size_mb: int = 100
    backup_count: int = 5
    analytics_enabled: bool = True


class DataPaths(BaseModel):
    """Configuration for various data file paths used by the application."""

    cv_path: str = "data/CV_Demo.pdf"
    about_me_path: str = "data/about_me.md"
    vector_db_path: str = "data/vector_db"
    analytics_log_path: str = "data/analytics.log"


def validate_https(value: str) -> str:
    url = HttpUrl(value)
    if (
        not value.startswith("https://")
        or url.username
        or url.password
        or "\\" in value
    ):
        raise ValueError("Expected an HTTPS URL without credentials")
    return value


SafeUrl = Annotated[str, AfterValidator(validate_https)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ProfileLink(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Text
    url: SafeUrl


ProjectId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]


class Profile(BaseModel):
    architecture_panel: bool = False
    model_config = ConfigDict(extra="forbid")
    role: str = ""
    bio: str = ""
    topics: list[Text] = []
    links: list[ProfileLink] = []
    photo: SafeUrl | None = None
    accent: Literal["jade", "indigo"] = "jade"
    actions: list[Literal["chat", "overview", "projects", "skills", "summary"]] = []
    overview: Text | None = None
    projects: Text | None = None
    project_options: dict[ProjectId, Text] = {}

    @model_validator(mode="after")
    def check_actions(self) -> Self:
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("Duplicate profile action")
        if "summary" in self.actions and "chat" not in self.actions:
            raise ValueError("Summary requires chat")
        if "skills" in self.actions and not self.topics:
            raise ValueError("Skills require profile topics")
        for action in ("overview", "projects"):
            if action in self.actions and not getattr(self, action):
                raise ValueError(f"Missing content for {action}")
        return self


class PublicProfile(Profile):
    name: Text


class CandidateConfig(BaseModel):
    """Configuration for candidate information displayed in the application."""

    name: Text = "Finn Behrendt"
    profile: Profile = Profile()
    email: str = "finn.behrendt@example.com"
    linkedin: str = "https://linkedin.com/in/finn-behrendt"
    github: str = "https://github.com/finnbehrendt"


class AppConfig(BaseSettings):
    """
    Main application configuration class that aggregates all sub-configurations.

    This includes environment settings, API keys, model configurations,
    rate limiting, security, logging, data paths, and invite codes.
    """

    environment: str = Field(default="development")
    debug: bool = False
    job_matching_enabled: bool = True
    conversation_retention_hours: int = Field(default=24, gt=0)
    review_mode: Literal["stats", "questions", "full"] = "stats"
    conversation_db: str = ""
    conversation_max_turns: int = Field(default=20, gt=0)
    conversation_idle_minutes: int = Field(default=30, gt=0)
    conversation_capacity: int = Field(default=100, gt=0)
    monitoring_destination: Literal["off", "mlflow"] = "off"
    monitoring_sample_percent: int = Field(default=100, ge=0, le=100)
    monitoring_mlflow_tracking_uri: str = Field(default="", repr=False)
    openai_api_key: SecretStr | None = Field(
        default=None, alias="OPENAI_API_KEY", repr=False
    )
    llm_api_key: SecretStr | None = Field(default=None, alias="LLM_API_KEY", repr=False)
    embedding_api_key: SecretStr | None = Field(
        default=None, alias="EMBEDDING_API_KEY", repr=False
    )
    langsmith_api_key: str | None = Field(default=None, alias="LANGSMITH_API_KEY")

    llm: LLMConfig = LLMConfig()
    ollama: OllamaConfig = OllamaConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    vectorstore: VectorStoreConfig = VectorStoreConfig()
    rate_limit: RateLimitConfig = RateLimitConfig()
    security: SecurityConfig = SecurityConfig()
    logging: LoggingConfig = LoggingConfig()
    data: DataPaths = DataPaths()
    candidate: CandidateConfig = CandidateConfig()
    # Keep environment values atomic until source precedence is resolved.
    invite_codes: Annotated[dict[str, Any], NoDecode] = Field(
        default_factory=dict, repr=False
    )

    # Chat fallback response for guardrails
    chat_fallback_response: str = (
        "I'm sorry, but I cannot provide a response to that query."
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "allow"
        hide_input_in_errors = True

    def __init__(self, **kwargs: Any) -> None:
        if "INVITE_CODES" in kwargs:
            kwargs["invite_codes"] = kwargs.pop("INVITE_CODES")
        super().__init__(**kwargs)

    @field_validator("invite_codes", mode="before")
    @classmethod
    def validate_invites(cls, raw: object) -> dict[str, Any]:
        return _access_codes(raw)

    @property
    def monitoring_enabled(self) -> bool:
        return self.monitoring_destination != "off"


def _access_codes(raw: object) -> dict[str, Any]:
    """Reject malformed access rules without echoing credentials."""
    codes = raw
    if isinstance(raw, str):
        try:
            codes = json.loads(raw)
        except ValueError:
            raise ValueError("INVITE_CODES must be a JSON object") from None
    if not isinstance(codes, dict) or any(
        not isinstance(key, str)
        or not key.strip()
        or not isinstance(info, dict)
        or not isinstance(info.get("active"), bool)
        for key, info in codes.items()
    ):
        raise ValueError(
            "INVITE_CODES requires nonempty codes with a boolean active field"
        )
    return codes


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Recursively merge two dictionaries.

    Values from the override dictionary take precedence over those in the base dictionary.
    Nested dictionaries are merged recursively.

    Args:
        base (Dict[str, Any]): The base dictionary to be merged into.
        override (Dict[str, Any]): The dictionary with overriding values.

    Returns:
        Dict[str, Any]: The merged dictionary.
    """
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def _local_environment() -> dict[str, str | None]:
    path = Path(".env")
    if not path.is_file():
        return {}
    # dotenv_values silently skips syntax errors. A skipped access rule
    # could otherwise leave a development server open to anonymous users.
    with path.open(encoding="utf-8") as stream:
        for binding in parse_stream(stream):
            if binding.error or (
                binding.key == "INVITE_CODES" and binding.value is None
            ):
                raise ValueError(
                    "Invalid .env declaration. Check INVITE_CODES and quoting."
                )
        stream.seek(0)
        return dotenv_values(stream=stream)


def load_config() -> AppConfig:
    """
    Load and merge configuration from YAML files and environment variables.

    Loads the base configuration from 'config/base.yml' and environment-specific overrides
    from 'config/{ENVIRONMENT}.yml'. Then overlays these settings with environment variables
    and returns a fully constructed AppConfig instance.

    Returns:
        AppConfig: The loaded and merged application configuration.
    """
    dotenv_disabled = os.getenv("PYTHON_DOTENV_DISABLED", "").casefold() in {
        "1",
        "true",
        "t",
        "yes",
        "y",
    }
    environment = {
        **({} if dotenv_disabled else _local_environment()),
        **os.environ,
    }
    env = environment.get("ENVIRONMENT") or "development"
    base = Path("config/base.yml")
    override = Path(f"config/{env}.yml")

    merged_data: dict[str, Any] = {}

    if base.exists():
        with open(base, "r") as f:
            merged_data = yaml.safe_load(f) or {}

    if override.exists():
        with open(override, "r") as f:
            override_data = yaml.safe_load(f) or {}
        # A replacement project catalog must not keep selectable IDs from the demo.
        profile = override_data.get("candidate", {}).get("profile", {})
        if isinstance(profile, dict) and {"projects", "project_options"}.intersection(
            profile
        ):
            merged_data.get("candidate", {}).get("profile", {}).pop(
                "project_options", None
            )
        if "invite_codes" in override_data:
            merged_data.pop("invite_codes", None)
        merged_data = deep_merge(merged_data, override_data)

    # Explicit public access is {}, never a missing production secret.
    codes = environment.get("INVITE_CODES")
    if codes is not None:
        merged_data["invite_codes"] = codes
    elif env == "production" and not merged_data.get("invite_codes"):
        raise ValueError("Set INVITE_CODES in production ({} for public access)")

    overrides = {
        "RATE_LIMIT_REQUESTS_PER_MINUTE": ("rate_limit", "requests_per_minute"),
        "RATE_LIMIT_BURST": ("rate_limit", "burst_limit"),
        "RATE_LIMIT_ENABLED": ("rate_limit", "enabled"),
        "LLM_PROVIDER": ("llm", "provider"),
        "LLM_MODEL": ("llm", "model"),
        "LLM_TEMPERATURE": ("llm", "temperature"),
        "LLM_TIMEOUT": ("llm", "timeout"),
        "LLM_BASE_URL": ("llm", "base_url"),
        "OLLAMA_ENDPOINT": ("ollama", "endpoint"),
        "OLLAMA_TIMEOUT": ("ollama", "timeout"),
        "EMBEDDING_PROVIDER": ("embedding", "provider"),
        "EMBEDDING_MODEL": ("embedding", "model"),
        "EMBEDDING_BASE_URL": ("embedding", "base_url"),
        "EMBEDDING_TIMEOUT": ("embedding", "timeout"),
    }
    for variable, (section, field) in overrides.items():
        value = environment.get(variable)
        if value is not None and value.strip():
            merged_data.setdefault(section, {})[field] = value.strip()

    # Pydantic validates the resulting settings, including numeric values.
    return (
        AppConfig(_env_file=None, **merged_data)
        if dotenv_disabled
        else AppConfig(**merged_data)
    )


def render_chat_system_prompt(template: str, candidate_name: str) -> str:
    """Apply the candidate substitution before LangChain binds the context."""
    return template.format(candidate_name=candidate_name)


config = load_config()
