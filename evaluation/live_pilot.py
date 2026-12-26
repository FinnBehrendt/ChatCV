"""Run a time-limited, explicitly experimental MLflow live evaluation."""

import argparse
import fcntl
import os
import re
import signal
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import gettempdir
from time import sleep, time_ns

import httpx
from mlflow import MlflowClient
from mlflow.entities.gateway_endpoint import GatewayModelLinkageType
from mlflow.genai.scorers import Scorer
from mlflow.genai.scorers.registry import MlflowTrackingStore
from mlflow.store.tracking.rest_store import RestStore
from mlflow.utils.rest_utils import MlflowHostCreds

from app.monitoring.mlflow import LIVE_EXPERIMENT
from evaluation.judges.live import DEFAULT_MODEL, TRACE_FILTER, LiveJudgeDefinition
from evaluation.monitoring.evidence import evidence_run, log_evidence

DEFINITION_ARTIFACT = "live_judge_definition.json"
REGULAR_RUN_KIND = "regular-live-judge"
SCORER_PREFIXES = ("experimental_", "regular_")
_DEFAULT_OLLAMA_URI = "http://localhost:11434"


def local_url(value: str) -> httpx.URL:
    url = httpx.URL(value)
    if (
        url.scheme != "http"
        or url.host not in {"localhost", "127.0.0.1", "::1"}
        or url.userinfo
        or url.query
        or url.fragment
        or url.path != "/"
    ):
        raise ValueError("Use a loopback HTTP address with no path or credentials")
    return url


def verified_definition(
    tracking_uri: str, endpoint_name: str, model_name: str
) -> LiveJudgeDefinition:
    """Verify the gateway route and identify the installed Ollama model by digest."""
    local_url(tracking_uri)
    store = RestStore(lambda: MlflowHostCreds(tracking_uri))
    endpoint = store.get_gateway_endpoint(name=endpoint_name)
    mappings = endpoint.model_mappings
    if (
        endpoint.usage_tracking
        or endpoint.fallback_config is not None
        or len(mappings) != 1
        or mappings[0].linkage_type != GatewayModelLinkageType.PRIMARY
    ):
        raise ValueError(
            "Use a dedicated gateway with one primary and usage tracking off"
        )
    model = mappings[0].model_definition
    if (
        model is None
        or model.provider != "ollama"
        or model.model_name != model_name
        or model.secret_id is None
    ):
        raise ValueError("The gateway must use the selected Ollama model")
    connection = store.get_secret_info(secret_id=model.secret_id)
    api_base = (connection.auth_config or {}).get("api_base")
    ollama_uri = _DEFAULT_OLLAMA_URI
    if api_base:
        if httpx.URL(api_base).path.rstrip("/") != "/v1":
            raise ValueError("The local Ollama gateway base must end in /v1")
        ollama_uri = api_base.removesuffix("/").removesuffix("/v1")

    url = local_url(ollama_uri).join("/api/tags")
    response = httpx.get(url, timeout=5.0, trust_env=False).raise_for_status()
    for entry in response.json()["models"]:
        if entry["name"] == model_name and re.fullmatch(
            r"[a-f0-9]{64}", entry["digest"]
        ):
            return LiveJudgeDefinition(
                model_name, entry["digest"], gateway_endpoint_id=endpoint.endpoint_id
            )
    raise ValueError(
        "Install the selected model beforehand and use its exact Ollama name"
    )


@contextmanager
def verified_inference(
    expected: LiveJudgeDefinition,
    current: Callable[[], LiveJudgeDefinition],
) -> Iterator[None]:
    """Keep model checks outside the recoverable scorer error handler."""
    if current() != expected:
        raise ValueError("Gateway model changed before scoring")
    try:
        yield
    finally:
        if current() != expected:
            raise ValueError("Gateway model changed while scoring")


def live_experiment_id(client: MlflowClient) -> str:
    experiment = client.get_experiment_by_name(LIVE_EXPERIMENT)
    if experiment is None or experiment.lifecycle_stage != "active":
        raise ValueError("Create the dedicated live monitoring experiment first")
    return experiment.experiment_id


@contextmanager
def exclusive_scoring(store: MlflowTrackingStore, experiment_id: str) -> Iterator[None]:
    # The supported operator commands run locally. Serialize their check and start.
    lock_path = Path(gettempdir()) / f"chatcv-live-scoring-{os.getuid()}.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another local live scoring command is active") from error
        if any(
            scorer.sample_rate
            for scorer in store.list_scorers(experiment_id)
            if scorer.name.startswith(SCORER_PREFIXES)
        ):
            raise ValueError(
                "Stop the active ChatCV scorers before starting another selection"
            )
        yield


@contextmanager
def online_scorers(
    store: MlflowTrackingStore,
    experiment_id: str,
    scorers: Sequence[Scorer],
    filter_string: str,
) -> Iterator[None]:
    started: list[Scorer] = []
    try:
        for scorer in scorers:
            started.append(scorer)
            active = store.upsert_online_scoring_config(
                scorer=scorer,
                experiment_id=experiment_id,
                sample_rate=1.0,
                filter_string=filter_string,
            )
            if active.scorer_version != scorer.scorer_version:
                raise ValueError("Registered scorer version changed during activation")
        yield
    finally:
        stop_errors = []
        for scorer in started:
            try:
                store.upsert_online_scoring_config(
                    scorer=scorer, experiment_id=experiment_id, sample_rate=0.0
                )
            except Exception as error:  # noqa: BLE001
                error.add_note(
                    f"Could not stop {scorer.name}. Disable it in the MLflow experiment."
                )
                stop_errors.append(error)
        if stop_errors:
            raise ExceptionGroup("Live scoring cleanup failed", stop_errors)


@contextmanager
def experimental_scoring(
    tracking_uri: str, endpoint_name: str, model_name: str = DEFAULT_MODEL
) -> Iterator[str]:
    """Activate the three native scorers for one explicitly scoped pilot."""
    definition = verified_definition(tracking_uri, endpoint_name, model_name)
    client = MlflowClient(tracking_uri=tracking_uri)
    store = MlflowTrackingStore(tracking_uri)
    experiment_id = live_experiment_id(client)
    with exclusive_scoring(store, experiment_id):
        scorers = definition.scorers(f"gateway:/{endpoint_name}")
        for scorer in scorers:
            store.register_scorer(experiment_id, scorer)
        with evidence_run(client, experiment_id, "experimental-live-judge") as run_id:
            start_ms = time_ns() // 1_000_000
            with online_scorers(
                store,
                experiment_id,
                scorers,
                f"{TRACE_FILTER} AND timestamp_ms >= {start_ms}",
            ):
                try:
                    yield run_id
                except KeyboardInterrupt:
                    pass
            log_evidence(
                client,
                run_id,
                DEFINITION_ARTIFACT,
                {
                    **definition.manifest(),
                    "fingerprint": definition.fingerprint,
                    "gateway_endpoint": endpoint_name,
                    "scorer_versions": {s.name: s.scorer_version for s in scorers},
                    "selection": {
                        "start_ms": start_ms,
                        "end_ms": time_ns() // 1_000_000,
                    },
                },
            )


def _terminate(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimental", action="store_true", required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--gateway-endpoint", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")

    signal.signal(signal.SIGTERM, _terminate)
    with (
        suppress(KeyboardInterrupt),
        experimental_scoring(
            args.tracking_uri, args.gateway_endpoint, args.model
        ) as run_id,
    ):
        print(
            f"Experimental scoring active. MLflow definition run: {run_id}", flush=True
        )
        sleep(args.seconds)


if __name__ == "__main__":
    main()
