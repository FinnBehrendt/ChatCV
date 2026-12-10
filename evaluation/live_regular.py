"""Activate one manually approved live judge on the local MLflow tracker."""

import argparse
import signal
from collections.abc import Callable, Sequence
from dataclasses import replace
from time import monotonic, sleep, time_ns

import httpx
import mlflow
from mlflow import MlflowClient
from mlflow.entities import AssessmentSource, AssessmentSourceType, Feedback, Trace
from mlflow.exceptions import MlflowException
from mlflow.genai.scorers import Scorer
from mlflow.genai.scorers.registry import MlflowTrackingStore
from mlflow.tracing.constant import AssessmentMetadataKey

from evaluation.live_evidence import evidence_run, log_evidence, tracking_uri
from evaluation.live_export import DEFAULT_FEEDBACK_GRACE
from evaluation.live_judge import TRACE_FILTER, LiveJudgeDefinition
from evaluation.live_pilot import (
    DEFINITION_ARTIFACT,
    REGULAR_RUN_KIND,
    exclusive_scoring,
    live_experiment_id,
    local_url,
    verified_definition,
)
from evaluation.live_review import approved_scorers, load_approval
from evaluation.runtime import configure_environment
from evaluation.traces import root_span


def score_trace(
    trace: Trace,
    scorers: Sequence[Scorer],
    definition: LiveJudgeDefinition,
    current_definition: Callable[[], LiveJudgeDefinition],
) -> None:
    """Finish each inference locally; publish nothing if its identity changed."""
    root = root_span(trace)
    inputs = {"question": root.inputs["question"]}
    outputs = {
        "answer": root.outputs["answer"],
        "evidence": [
            {"position": passage["position"], "text": passage["text"]}
            for passage in root.outputs["evidence"]
        ],
    }
    for scorer in scorers:
        if current_definition() != definition:
            raise ValueError("Gateway model changed before scoring")
        with mlflow.tracing.context(enabled=False):
            try:
                feedback = scorer(inputs=inputs, outputs=outputs)
            except Exception:  # noqa: BLE001
                feedback = Feedback(
                    name=scorer.name, error=RuntimeError("Judge call failed")
                )
        if current_definition() != definition:
            raise ValueError("Gateway model changed while scoring")
        if not isinstance(feedback, Feedback):
            feedback = Feedback(
                name=scorer.name, error=RuntimeError("Invalid judge response")
            )
        mlflow.log_feedback(
            trace_id=trace.info.trace_id,
            name=scorer.name,
            value=feedback.value,
            rationale=feedback.rationale,
            error=feedback.error,
            source=AssessmentSource(
                source_type=AssessmentSourceType.LLM_JUDGE, source_id=scorer.name
            ),
            metadata={
                AssessmentMetadataKey.SCORER_NAME: scorer.name,
                AssessmentMetadataKey.SCORER_VERSION: str(scorer.scorer_version),
            },
        )


def score_window(
    client: MlflowClient,
    experiment_id: str,
    scorers: Sequence[Scorer],
    definition: LiveJudgeDefinition,
    current_definition: Callable[[], LiveJudgeDefinition],
    start_ms: int,
    seconds: int,
    *,
    drain_seconds: float = DEFAULT_FEEDBACK_GRACE.total_seconds(),
) -> int:
    """Poll a closed start-time window, including traces exported during its drain.

    No native online jobs are scheduled: returning means all our model calls ended.
    Missing exports after the bounded drain remain visible in coverage/loss counts.
    """
    end_ms = start_ms + 1000 * seconds
    deadline = monotonic() + seconds + drain_seconds
    seen: set[str] = set()
    interrupted = False
    while True:
        token = None
        while True:
            page = client.search_traces(
                experiment_ids=[experiment_id],
                filter_string=f"{TRACE_FILTER} AND timestamp_ms >= {start_ms} AND timestamp_ms < {end_ms}",
                max_results=100,
                page_token=token,
            )
            for trace in page:
                if trace.info.trace_id not in seen:
                    score_trace(trace, scorers, definition, current_definition)
                    seen.add(trace.info.trace_id)
            if not page.token:
                break
            token = page.token
        remaining = deadline - monotonic()
        if remaining <= 0:
            return end_ms
        try:
            sleep(min(5, remaining))
        except KeyboardInterrupt:
            # Close admission early but still drain the selected window. A second
            # interrupt aborts the run (and cannot leave server-side jobs behind).
            if interrupted:
                raise
            interrupted = True
            end_ms = min(end_ms, time_ns() // 1_000_000)
            deadline = monotonic() + drain_seconds


def activate_regular(uri: str, approval_run_id: str, seconds: int) -> str:
    """Check exact evidence and run the verified scorer snapshots locally."""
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
                print(
                    f"Regular scoring active. MLflow definition run: {run_id}",
                    flush=True,
                )
                end_ms = score_window(
                    client,
                    experiment_id,
                    scorers,
                    definition,
                    current_definition,
                    start_ms,
                    seconds,
                )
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
