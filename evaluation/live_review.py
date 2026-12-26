"""Run blind MLflow review, evaluate a local judge and explicitly approve it."""

import argparse
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import mlflow
from mlflow import MlflowClient
from mlflow.entities import AssessmentSourceType, Feedback, Run, TraceState
from mlflow.exceptions import MlflowException
from mlflow.genai.label_schemas import InputCategorical, list_label_schemas
from mlflow.genai.review_queues import get_review_queue, list_review_queue_items
from mlflow.genai.scorers import Scorer
from mlflow.genai.scorers.registry import MlflowTrackingStore

from evaluation.datasets import content_hash
from evaluation.judges.live import (
    CRITERIA,
    DEFAULT_MODEL,
    LIVE_TASK,
    LiveJudgeDefinition,
)
from evaluation.live_pilot import (
    live_experiment_id,
    local_url,
    verified_definition,
    verified_inference,
)
from evaluation.metrics.live import ratio, summarize
from evaluation.monitoring.cases import Judgment
from evaluation.monitoring.evidence import (
    evidence_run,
    exact_run_id,
    exact_scorer_versions,
    log_evidence,
    read_evidence,
    tracking_uri,
)
from evaluation.monitoring.export import make_judgment
from evaluation.review.cases import Split, SyntheticCase, SyntheticDataset, load_dataset
from evaluation.review.holdout import (
    HOLDOUT_VERSION,
    bind_capture,
    load_holdout,
    validate_holdout,
)
from evaluation.review.reference import create_dropdown_review_queue
from evaluation.runtime import configure_environment
from evaluation.traces import root_span

_REVIEW_EXPERIMENT_PREFIX = "ChatCV Blind Live Judge Review - "
_EVIDENCE_EXPERIMENT = "ChatCV Live Judge Evidence"
_QUEUE_NAME = "Live answer review"
_REVIEW_KIND = "live-judge-blind-review"
_EVALUATION_KIND = "live-judge-evaluation"
_APPROVAL_KIND = "live-judge-manual-approval"
_REVIEW_ARTIFACT = "blind_review.json"
REPORT_ARTIFACT = "live_judge_report.json"
_APPROVAL_ARTIFACT = "manual_approval.json"


def _dropdown_fields() -> dict[str, tuple[InputCategorical, str]]:
    return {
        criterion.key: (
            InputCategorical(options=list(criterion.labels)),
            criterion.rubric,
        )
        for criterion in CRITERIA
    }


def create_blind_review(
    client: MlflowClient, split: Split, *, holdout: Path | None = None
) -> tuple[str, str]:
    """Publish only judge inputs to a fresh experiment with three human dropdowns."""
    if holdout is not None and split != "validation":
        raise ValueError("Fresh questions are reserved for validation")
    dataset = load_holdout(holdout) if holdout is not None else load_dataset()
    snapshot: dict[str, Any] = {}
    if holdout is not None:
        snapshot["capture"] = dataset.capture
        snapshot["responses"] = [
            case.model_dump(include={"case_id", "question", "answer", "passages"})
            for case in dataset.cases
        ]
    experiment_id = client.create_experiment(
        f"{_REVIEW_EXPERIMENT_PREFIX}{split} - {uuid4().hex[:12]}"
    )
    with evidence_run(client, experiment_id, _REVIEW_KIND) as run_id:
        trace_ids = {}
        for case in dataset.cases:
            if case.split != split:
                continue
            span = client.start_trace(
                "Review answer", inputs=case.inputs, experiment_id=experiment_id
            )
            client.end_trace(span.trace_id, outputs=case.outputs)
            trace_ids[case.case_id] = span.trace_id
        mlflow.flush_trace_async_logging()
        queue_id = create_dropdown_review_queue(
            experiment_id, _QUEUE_NAME, list(trace_ids.values()), _dropdown_fields()
        )
        log_evidence(
            client,
            run_id,
            _REVIEW_ARTIFACT,
            {
                "task": LIVE_TASK,
                "split": split,
                "dataset": dataset.identity(split),
                "rubric": {criterion.key: criterion.rubric for criterion in CRITERIA},
                "queue_id": queue_id,
                "trace_ids": trace_ids,
                **snapshot,
            },
        )
    return run_id, queue_id


def _review_dataset(client: MlflowClient, run_id: str) -> SyntheticDataset:
    run = client.get_run(exact_run_id(run_id))
    review = read_evidence(client, run, _REVIEW_KIND, _REVIEW_ARTIFACT)
    if "responses" in review:
        if "capture" not in review:
            raise ValueError(
                "Fresh review responses require a verified capture receipt"
            )
        dataset = validate_holdout(review["responses"])
        bind_capture(dataset, review["responses"], review["capture"])
        return dataset
    return load_dataset()


def _collect_reviews(
    client: MlflowClient, run_id: str, dataset: SyntheticDataset
) -> tuple[Split, list[dict[str, Any]]]:
    run = client.get_run(exact_run_id(run_id))
    review = read_evidence(client, run, _REVIEW_KIND, _REVIEW_ARTIFACT)
    split = review.get("split")
    if split not in ("calibration", "validation"):
        raise ValueError("Invalid blind review split")
    cases = [case for case in dataset.cases if case.split == split]
    trace_ids = review.get("trace_ids", {})
    if (
        review.get("task") != LIVE_TASK
        or review.get("dataset") != dataset.identity(split)
        or review.get("rubric") != {c.key: c.rubric for c in CRITERIA}
        or set(trace_ids) != {case.case_id for case in cases}
        or len(set(trace_ids.values())) != len(cases)
    ):
        raise ValueError("Blind review does not match the dataset and rubric")
    queue = get_review_queue(review["queue_id"])
    if queue.experiment_id != run.info.experiment_id:
        raise ValueError("Blind review queue belongs to a different experiment")
    active_fields = {
        field.name: (field.input, field.instruction)
        for field in list_label_schemas(run.info.experiment_id)
        if field.schema_id in queue.schema_ids
    }
    if active_fields != _dropdown_fields():
        raise ValueError("Blind review dropdowns differ from the rubric")
    items = list_review_queue_items(queue.queue_id, max_results=100)
    if items.token or {item.item_id for item in items} != set(trace_ids.values()):
        raise ValueError("Blind review queue membership differs from the review run")
    completed = {item.item_id: item for item in items if item.status == "complete"}
    records = []
    for case in cases:
        trace_id = trace_ids[case.case_id]
        trace = client.get_trace(trace_id, display=False)
        root = root_span(trace)
        if (
            trace.info.experiment_id != run.info.experiment_id
            or trace.info.state != TraceState.OK
            or root.inputs != case.inputs
            or root.outputs != case.outputs
            or any(
                assessment.source.source_type != AssessmentSourceType.HUMAN
                for assessment in trace.info.assessments
            )
        ):
            raise ValueError(f"{case.case_id} does not match the blind review trace")
        human: dict[str, dict[str, Any]] = {}
        for criterion in CRITERIA:
            reviews = [
                assessment
                for assessment in trace.info.assessments
                if isinstance(assessment, Feedback)
                and assessment.valid is not False
                and assessment.name == criterion.key
            ]
            if len(reviews) != 1:
                human[criterion.key] = {
                    "status": "missing" if not reviews else "invalid"
                }
                continue
            feedback = reviews[0]
            status = (
                "valid"
                if feedback.value in criterion.labels and feedback.error is None
                else "invalid"
            )
            human[criterion.key] = {
                "status": status,
                "value": feedback.value,
                "comment": feedback.rationale,
                "assessment_id": feedback.assessment_id,
                "source_id": feedback.source.source_id,
            }
        item = completed.get(trace_id)
        records.append(
            {
                "case_id": case.case_id,
                "trace_id": trace_id,
                "completed_by": item.completed_by if item else None,
                "human": human,
            }
        )
    return split, records


def registered_scorers(
    store: MlflowTrackingStore,
    experiment_id: str,
    definition: LiveJudgeDefinition,
    endpoint: str,
    *,
    prepare: bool = False,
) -> list[Scorer]:
    """Use exact current serialized scorer versions and detect registry drift."""
    existing = {scorer.name: scorer for scorer in store.list_scorers(experiment_id)}
    result = []
    for expected in definition.scorers(f"gateway:/{endpoint}"):
        current = existing.get(expected.name)
        if current is None and prepare:
            store.register_scorer(experiment_id, expected)
            current = store.get_scorer(experiment_id, expected.name)
        if current is None or current.model_dump() != expected.model_dump():
            raise ValueError(f"Registered scorer definition differs: {expected.name}")
        result.append(current)
    return result


def scorer_versions(scorers: list[Scorer]) -> dict[str, Any]:
    versions = {scorer.name: scorer.scorer_version for scorer in scorers}
    if not exact_scorer_versions(versions):
        raise ValueError("Registered scorers must have exact numeric versions")
    return versions


def _judge_report(
    cases: list[SyntheticCase],
    records: list[dict[str, Any]],
    scorers: list[Scorer],
    verified: LiveJudgeDefinition,
    current_definition: Callable[[], LiveJudgeDefinition],
) -> dict[str, Any]:
    mlflow_judgments = []
    for case, record in zip(cases, records, strict=True):
        judgments = {}
        for criterion, scorer in zip(CRITERIA, scorers, strict=True):
            with verified_inference(verified, current_definition):
                try:
                    feedback = scorer(inputs=case.inputs, outputs=case.outputs)
                    judgments[criterion.key] = (
                        make_judgment(
                            criterion, feedback, set(range(1, len(case.passages) + 1))
                        )
                        if isinstance(feedback, Feedback)
                        else Judgment(status="invalid")
                    )
                except Exception as error:  # noqa: BLE001
                    judgments[criterion.key] = Judgment(
                        status="error", error_code=type(error).__name__
                    )
        mlflow_judgments.append(judgments)
        record["judge"] = {key: value.model_dump() for key, value in judgments.items()}

    breakdown = summarize(mlflow_judgments, scope="split_cases")
    for criterion in CRITERIA:
        key = criterion.key
        statuses = Counter(record["human"][key]["status"] for record in records)
        disagreements = []
        paired = 0
        for record in records:
            human, judge = record["human"][key], record["judge"][key]
            if human["status"] == judge["status"] == "valid":
                paired += 1
                if human["value"] != judge["value"]:
                    disagreements.append(
                        {
                            "case_id": record["case_id"],
                            "human": human["value"],
                            "judge": judge["value"],
                        }
                    )
        breakdown[key].update(
            human_coverage=ratio(statuses["valid"], len(cases), "split_cases"),
            human_statuses={
                status: statuses[status] for status in ("valid", "missing", "invalid")
            },
            paired_coverage=ratio(paired, len(cases), "split_cases"),
            agreement=ratio(
                paired - len(disagreements), paired, "paired_valid_judgments"
            ),
            disagreements=disagreements,
        )
    return breakdown


def evaluate_review(
    client: MlflowClient, uri: str, review_run_id: str, endpoint: str, model: str
) -> tuple[str, str, dict[str, Any]]:
    dataset = _review_dataset(client, review_run_id)
    split, records = _collect_reviews(client, review_run_id, dataset)
    if not all(
        record["completed_by"]
        and all(rating["status"] == "valid" for rating in record["human"].values())
        for record in records
    ):
        raise ValueError(
            "Complete each blind review item and all three dropdowns before scoring"
        )

    def current_definition() -> LiveJudgeDefinition:
        return verified_definition(uri, endpoint, model)

    verified = current_definition()
    versions = {}
    live_id = None
    if split == "validation":
        definition = replace(verified, mode="regular")
        live_id = live_experiment_id(client)
        store = MlflowTrackingStore(uri)
        scorers = registered_scorers(store, live_id, definition, endpoint, prepare=True)
        versions = scorer_versions(scorers)
    else:
        definition = verified
        scorers = definition.scorers(f"gateway:/{endpoint}")

    cases = [case for case in dataset.cases if case.split == split]
    with mlflow.tracing.context(enabled=False):
        breakdown = _judge_report(cases, records, scorers, verified, current_definition)
    if (
        live_id is not None
        and scorer_versions(registered_scorers(store, live_id, definition, endpoint))
        != versions
    ):
        raise ValueError("Registered scorer versions changed while scoring")
    experiment = client.get_experiment_by_name(_EVIDENCE_EXPERIMENT)
    evidence_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(_EVIDENCE_EXPERIMENT)
    )
    report = {
        "schema_version": 1,
        "task": LIVE_TASK,
        "split": split,
        "dataset": dataset.identity(split),
        "review_run_id": review_run_id,
        "live_experiment_id": live_id,
        "judge": {
            **definition.manifest(),
            "fingerprint": definition.fingerprint,
            "gateway_endpoint": endpoint,
            "scorer_versions": versions,
        },
        "case_count": len(cases),
        "criteria": breakdown,
        "cases": records,
    }
    with evidence_run(client, evidence_id, _EVALUATION_KIND) as run_id:
        digest = log_evidence(client, run_id, REPORT_ARTIFACT, report)
    return run_id, digest, report


def _validation_report(
    client: MlflowClient, run_id: str, digest: str
) -> tuple[Run, dict[str, Any]]:
    run = client.get_run(exact_run_id(run_id))
    report = read_evidence(client, run, _EVALUATION_KIND, REPORT_ARTIFACT)
    dataset = _review_dataset(client, report["review_run_id"])
    expected_ids = [
        case.case_id for case in dataset.cases if case.split == "validation"
    ]
    records = report.get("cases", [])
    if (
        digest != content_hash(report)
        or report.get("schema_version") != 1
        or report.get("task") != LIVE_TASK
        or report.get("split") != "validation"
        or report.get("dataset") != dataset.identity("validation")
        or report.get("case_count") != len(expected_ids)
        or [record["case_id"] for record in records] != expected_ids
    ):
        raise ValueError(
            "Approval requires the exact held-out validation report and hash"
        )
    if report["dataset"]["version"] != HOLDOUT_VERSION:
        raise ValueError("Approval requires fresh questions outside the demo cases")
    if not report["dataset"].get("capture_sha256"):
        raise ValueError("Approval requires a verified capture receipt")
    split, current_reviews = _collect_reviews(client, report["review_run_id"], dataset)
    if split != "validation" or current_reviews != [
        {key: value for key, value in record.items() if key != "judge"}
        for record in records
    ]:
        raise ValueError("Blind review evidence differs from the validation snapshot")
    if any(
        not record["completed_by"]
        or any(
            record[role][criterion.key]["status"] != "valid"
            or record[role][criterion.key]["value"] not in criterion.labels
            for role in ("human", "judge")
            for criterion in CRITERIA
        )
        for record in records
    ):
        raise ValueError(
            "Approval requires full paired coverage for every validation criterion"
        )
    return run, report


def _approval_payload(
    validation_run_id: str, digest: str, report: dict[str, Any], approver: str
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "decision": "approved",
        "approver": approver,
        "validation_run_id": validation_run_id,
        "report_sha256": digest,
        **{
            key: report[key]
            for key in ("task", "dataset", "judge", "live_experiment_id")
        },
    }


def approved_scorers(
    store: MlflowTrackingStore,
    experiment_id: str,
    definition: LiveJudgeDefinition,
    endpoint: str,
    report: dict[str, Any],
) -> list[Scorer]:
    judge = report["judge"]
    expected = {
        **definition.manifest(),
        "fingerprint": definition.fingerprint,
        "gateway_endpoint": endpoint,
    }
    if (
        report["live_experiment_id"] != experiment_id
        or {key: value for key, value in judge.items() if key != "scorer_versions"}
        != expected
    ):
        raise ValueError("Current judge configuration differs from held-out validation")
    scorers = registered_scorers(store, experiment_id, definition, endpoint)
    if scorer_versions(scorers) != judge.get("scorer_versions"):
        raise ValueError("Registered scorer versions differ from held-out validation")
    return scorers


def approve_review(
    client: MlflowClient, uri: str, validation_run_id: str, digest: str, approver: str
) -> str:
    """Record the operator's explicit decision for a single inspected report."""
    if not approver.strip() or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        raise ValueError("Provide the approver name and exact report SHA-256")
    run, report = _validation_report(client, validation_run_id, digest)
    judge = report["judge"]
    definition = replace(
        verified_definition(uri, judge["gateway_endpoint"], judge["model"]),
        mode="regular",
    )
    approved_scorers(
        MlflowTrackingStore(uri),
        live_experiment_id(client),
        definition,
        judge["gateway_endpoint"],
        report,
    )
    with evidence_run(client, run.info.experiment_id, _APPROVAL_KIND) as run_id:
        log_evidence(
            client,
            run_id,
            _APPROVAL_ARTIFACT,
            _approval_payload(validation_run_id, digest, report, approver.strip()),
        )
    return run_id


def load_approval(client: MlflowClient, approval_run_id: str) -> dict[str, Any]:
    run = client.get_run(exact_run_id(approval_run_id))
    approval = read_evidence(client, run, _APPROVAL_KIND, _APPROVAL_ARTIFACT)
    validation_id = approval.get("validation_run_id", "")
    digest = approval.get("report_sha256", "")
    approver = approval.get("approver")
    validation_run, report = _validation_report(client, validation_id, digest)
    if (
        not isinstance(approver, str)
        or not approver.strip()
        or run.info.experiment_id != validation_run.info.experiment_id
        or approval != _approval_payload(validation_id, digest, report, approver)
    ):
        raise ValueError("The manual approval does not match the validation evidence")
    return approval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    review = commands.add_parser("prepare", help="Create one blind review queue")
    review.add_argument("--split", required=True, choices=["calibration", "validation"])
    review.add_argument(
        "--holdout",
        type=Path,
        help="Path to responses.json alongside its capture.json receipt",
    )
    evaluate = commands.add_parser(
        "evaluate", help="Score and compare completed reviews"
    )
    evaluate.add_argument("--review-run-id", required=True)
    evaluate.add_argument("--gateway-endpoint", required=True)
    evaluate.add_argument("--model", default=DEFAULT_MODEL)
    approve = commands.add_parser("approve", help="Record a human approval of a report")
    approve.add_argument("--validation-run-id", required=True)
    approve.add_argument("--report-sha256", required=True)
    approve.add_argument("--approver", required=True)
    args = parser.parse_args()
    configure_environment()
    try:
        local_url(args.tracking_uri)
        with tracking_uri(args.tracking_uri):
            client = MlflowClient(tracking_uri=args.tracking_uri)
            if args.command == "prepare":
                run_id, queue_id = create_blind_review(
                    client, args.split, holdout=args.holdout
                )
                print(f"Blind review run: {run_id}\nQueue: {queue_id}")
            elif args.command == "evaluate":
                run_id, digest, _ = evaluate_review(
                    client,
                    args.tracking_uri,
                    args.review_run_id,
                    args.gateway_endpoint,
                    args.model,
                )
                print(f"Evaluation run: {run_id}\nReport SHA-256: {digest}")
                print(
                    f"Inspect {REPORT_ARTIFACT} in the evaluation run before approval."
                )
            else:
                run_id = approve_review(
                    client,
                    args.tracking_uri,
                    args.validation_run_id,
                    args.report_sha256,
                    args.approver,
                )
                print(f"Manual approval run: {run_id}")
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        MlflowException,
        httpx.HTTPError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
