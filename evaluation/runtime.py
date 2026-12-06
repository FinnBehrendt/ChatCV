"""Shared local execution settings for the evaluation commands."""

import os

DEFAULT_MLFLOW_PORT = 5001
DEFAULT_EXPERIMENT = "ChatCV - Evaluation"
DEFAULT_DATASET = "ChatCV Demo Resume v1"


def tracking_uri(port: int = DEFAULT_MLFLOW_PORT) -> str:
    return f"http://127.0.0.1:{port}"


def configure_environment() -> None:
    """Set tracing and network defaults before importing the application or MLflow."""
    os.environ.update(
        {
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING_V2": "false",
            "PYTHON_DOTENV_DISABLED": "true",
            "ANONYMIZED_TELEMETRY": "false",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "MLFLOW_MODEL_CATALOG_URI": "",
            "MLFLOW_GENAI_EVAL_MAX_WORKERS": "1",
            "MLFLOW_SCORER_MAX_WORKERS": "1",
            "MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION": "true",
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )


def installed_models(endpoint: str) -> dict[str, str]:
    from ollama import Client

    client = Client(host=endpoint, timeout=10, trust_env=False)
    return {m.model: m.digest for m in client.list().models if m.model and m.digest}
