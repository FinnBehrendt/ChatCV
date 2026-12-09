"""Activate one manually approved live judge on the local MLflow tracker."""

import argparse
import signal
from dataclasses import replace
from time import monotonic, sleep, time_ns

import httpx
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.genai.scorers.registry import MlflowTrackingStore

from evaluation.live_evidence import evidence_run, log_evidence, tracking_uri
from evaluation.live_judge import TRACE_FILTER, LiveJudgeDefinition
from evaluation.live_pilot import (
    DEFINITION_ARTIFACT,
    REGULAR_RUN_KIND,
    exclusive_scoring,
    live_experiment_id,
    local_url,
    online_scorers,
    verified_definition,
)
from evaluation.live_review import approved_scorers, load_approval
from evaluation.runtime import configure_environment


def activate_regular(uri: str, approval_run_id: str, seconds: int) -> str:
    """Check exact evidence and keep only its registered scorers active."""
    local_url(uri)
    if seconds <= 0:
        raise ValueError("Duration must be positive")
    with tracking_uri(uri):
        client = MlflowClient(tracking_uri=uri)
        store = MlflowTrackingStore(uri)
        experiment_id = live_experiment_id(client)
        with exclusive_scoring(store, experiment_id):
            approval = load_approval(client, approval_run_id)
            judge = approval["judge"]
            endpoint, model = judge["gateway_endpoint"], judge["model"]

            def current_definition() -> LiveJudgeDefinition:
                return replace(
                    verified_definition(uri, endpoint, model), mode="regular"
                )

            definition = current_definition()
            scorers = approved_scorers(
                store, experiment_id, definition, endpoint, approval
            )
            with evidence_run(client, experiment_id, REGULAR_RUN_KIND) as run_id:
                start_ms = time_ns() // 1_000_000
                selection = {
                    "approval_run_id": approval_run_id,
                    "validation_run_id": approval["validation_run_id"],
                    "dataset": approval["dataset"],
                    "report_sha256": approval["report_sha256"],
                    "start_ms": start_ms,
                }
                planned_end_ms = start_ms + 1000 * seconds
                trace_filter = (
                    f"{TRACE_FILTER} AND timestamp_ms >= {start_ms}"
                    f" AND timestamp_ms < {planned_end_ms}"
                )
                with online_scorers(store, experiment_id, scorers, trace_filter):
                    print(
                        f"Regular scoring active. MLflow definition run: {run_id}",
                        flush=True,
                    )
                    deadline = monotonic() + seconds
                    try:
                        while (remaining := deadline - monotonic()) > 0:
                            sleep(min(15, remaining))
                            approved_scorers(
                                store,
                                experiment_id,
                                current_definition(),
                                endpoint,
                                approval,
                            )
                    except KeyboardInterrupt:
                        approved_scorers(
                            store,
                            experiment_id,
                            current_definition(),
                            endpoint,
                            approval,
                        )
                    end_ms = min(time_ns() // 1_000_000, planned_end_ms)
                log_evidence(
                    client,
                    run_id,
                    DEFINITION_ARTIFACT,
                    {**judge, "selection": {**selection, "end_ms": end_ms}},
                )
    return run_id


def _terminate(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--approval-run-id", required=True)
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    configure_environment()
    signal.signal(signal.SIGTERM, _terminate)
    try:
        run_id = activate_regular(args.tracking_uri, args.approval_run_id, args.seconds)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        MlflowException,
        httpx.HTTPError,
    ) as error:
        parser.error(str(error))
    print(f"Regular scoring stopped. Export with definition run {run_id}.")


if __name__ == "__main__":
    main()
