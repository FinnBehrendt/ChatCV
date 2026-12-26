"""Versioned artifacts for the local live judge workflow."""

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.environment_variables import MLFLOW_TRACKING_URI
from mlflow.tracking._tracking_service.utils import _use_tracking_uri

from evaluation.datasets import content_hash


@contextmanager
def tracking_uri(uri: str) -> Iterator[None]:
    previous_env = MLFLOW_TRACKING_URI.get()
    try:
        with _use_tracking_uri(uri):
            yield
    finally:
        if previous_env is None:
            MLFLOW_TRACKING_URI.unset()
        else:
            MLFLOW_TRACKING_URI.set(previous_env)


@contextmanager
def evidence_run(client: MlflowClient, experiment_id: str, kind: str) -> Iterator[str]:
    run_id = client.create_run(
        experiment_id, run_name=kind, tags={"chatcv.kind": kind}
    ).info.run_id
    try:
        yield run_id
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    else:
        client.set_terminated(run_id)


def read_dict(client: MlflowClient, run_id: str, artifact: str) -> dict[str, Any]:
    with TemporaryDirectory(prefix="chatcv-judge-evidence-") as directory:
        path = client.download_artifacts(run_id, artifact, directory)
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{artifact} must contain a JSON object")
    return value


def log_evidence(
    client: MlflowClient, run_id: str, artifact: str, payload: dict[str, Any]
) -> str:
    fingerprint = content_hash(payload)
    client.log_dict(run_id, payload, artifact)
    client.set_tag(run_id, "chatcv.evidence_sha256", fingerprint)
    return fingerprint


def read_evidence(
    client: MlflowClient, run: Run, kind: str, artifact: str
) -> dict[str, Any]:
    if (
        run.info.status != "FINISHED"
        or run.info.lifecycle_stage != "active"
        or run.data.tags.get("chatcv.kind") != kind
    ):
        raise ValueError(f"Choose a finished {kind} run")
    value = read_dict(client, run.info.run_id, artifact)
    if run.data.tags.get("chatcv.evidence_sha256") != content_hash(value):
        raise ValueError(f"{kind} evidence hash does not match")
    return value


def exact_scorer_versions(scorers: dict[str, Any]) -> bool:
    return all(type(version) is int and version >= 1 for version in scorers.values())


def exact_run_id(value: str) -> str:
    if re.fullmatch(r"[a-f0-9]{32}", value) is None:
        raise ValueError("Provide the exact MLflow run ID")
    return value
