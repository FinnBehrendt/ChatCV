"""Export selected live cases and report quality over the observed sample."""

import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Literal

from mlflow import MlflowClient
from mlflow.entities import Expectation, Feedback, Trace
from mlflow.tracing.constant import AssessmentMetadataKey
from pydantic import BaseModel, Field, StrictInt, model_validator

from app.monitoring.mlflow import (
    EVIDENCE_SOURCES_ATTRIBUTE,
    JUDGE_INPUT_SCHEMA,
    JUDGE_INPUT_TAG,
    SPAN_NAME,
)
from evaluation.judges.live import CRITERIA, Criterion, feedback_status

SCHEMA_VERSION: Final = 1
# MLflow waits five minutes before scheduling, polls once per minute, and
# can spend roughly three further minutes retrying a failed judge call.
DEFAULT_FEEDBACK_GRACE = timedelta(minutes=10)
FeedbackStatus = Literal["pending", "missing", "error", "invalid", "valid"]
AssessmentKind = Literal["judge_feedback", "human_feedback", "human_expectation"]
STATUSES: tuple[FeedbackStatus, ...] = (
    "pending",
    "missing",
    "error",
    "invalid",
    "valid",
)
NON_APPLICABLE = {"no_factual_claims", "not_applicable"}


class Passage(BaseModel):
    position: StrictInt
    text: str
    source: str | None = None


class Judgment(BaseModel):
    status: FeedbackStatus
    value: Any = None
    rationale: str | None = None
    evidence_positions: list[int] = Field(default_factory=list)
    unresolved_evidence_positions: list[int] = Field(default_factory=list)
    error_code: str | None = None


class OriginalAssessment(Judgment):
    name: str
    kind: AssessmentKind
    assessment_id: str | None
    overrides: str | None
    active: bool
    updated_at_ms: int | None
    scorer_name: str | None
    scorer_version: str | None
    scorer_mode: Literal["experimental", "regular"] | None = None


class CaseVersion(BaseModel):
    chat_model: str | None
    embedding_model: str | None
    rag_config_fingerprint: str | None
    judge_input_schema: str | None
    judge_fingerprint: str
    judge_model: str
    judge_model_digest: str
    judge_rubric_version: str
    judge_definition_run_id: str
    judge_mode: Literal["experimental", "regular"] = "experimental"


class LiveCase(BaseModel):
    schema_version: Literal[1]
    request_id: str
    trace_id: str
    started_at_ms: int
    duration_ms: int | None
    company: str | None
    question: str
    answer: str
    passages: list[Passage]
    versions: CaseVersion
    original_judge: dict[str, Judgment]
    original_assessments: dict[str, list[OriginalAssessment]]

    @model_validator(mode="after")
    def check_passage_positions(self) -> "LiveCase":
        positions = [passage.position for passage in self.passages]
        if any(position < 1 for position in positions) or positions != sorted(
            set(positions)
        ):
            raise ValueError("Passage positions must be positive and increasing")
        return self


class TraceLosses(BaseModel):
    queue_dropped: int | None = None
    export_failed: int | None = None
    discarded_at_shutdown: int | None = None


def make_judgment(
    criterion: Criterion,
    assessment: Feedback | Expectation,
    available: set[int],
) -> Judgment:
    if isinstance(assessment, Feedback):
        status = feedback_status(criterion, assessment)
        error_code = assessment.error_code
    else:
        status = "valid" if assessment.value in criterion.labels else "invalid"
        error_code = None
    cited = dict.fromkeys(
        int(match)
        for match in re.findall(r"\[P([0-9]{1,9})\]", assessment.rationale or "")
    )
    return Judgment(
        status=status,
        value=assessment.value,
        rationale=assessment.rationale,
        error_code=error_code,
        evidence_positions=[position for position in cited if position in available],
        unresolved_evidence_positions=[
            position for position in cited if position not in available
        ],
    )


def summarize(judgments: list[dict[str, Judgment]], *, scope: str) -> dict[str, Any]:
    total = len(judgments)
    per_criterion = {}
    for criterion in CRITERIA:
        results = [case[criterion.key] for case in judgments]
        statuses = Counter(result.status for result in results)
        labels = Counter(result.value for result in results if result.status == "valid")
        applicable = sum(
            labels[label] for label in criterion.labels if label not in NON_APPLICABLE
        )
        per_criterion[criterion.key] = {
            "statuses": {status: statuses[status] for status in STATUSES},
            "coverage": ratio(statuses["valid"], total, scope),
            "categories": {label: labels[label] for label in criterion.labels},
            "quality_distribution": {
                label: ratio(labels[label], applicable, "applicable_valid_judgments")
                for label in criterion.labels
                if label not in NON_APPLICABLE
            },
        }
    return per_criterion


def ratio(count: int, total: int, scope: str) -> dict[str, Any]:
    result = {"numerator": count, "denominator": total, "scope": scope}
    if total:
        return {**result, "rate": count / total}
    return result


def _assessments(
    trace: Trace,
    manifest: dict[str, Any],
    available: set[int],
    absent_status: Literal["pending", "missing"],
) -> tuple[dict[str, Judgment], dict[str, list[OriginalAssessment]]]:
    primary = {}
    originals = {}
    for criterion in CRITERIA:
        prefix = f"{manifest['mode']}_{criterion.key}_"
        expected_name = prefix + manifest["fingerprint"][:16]
        expected_version = str(manifest["scorer_versions"][expected_name])
        history = []
        matching = []
        for assessment in trace.info.assessments:
            human = assessment.source.source_type == "HUMAN"
            metadata = assessment.metadata or {}
            scorer_name = metadata.get(
                AssessmentMetadataKey.SCORER_NAME, assessment.name
            )
            scorer_version = metadata.get(AssessmentMetadataKey.SCORER_VERSION)
            namespace = re.fullmatch(
                rf"(experimental|regular)_{criterion.key}_[a-f0-9]{{16}}", scorer_name
            )
            kind: AssessmentKind
            if human and (assessment.name == criterion.key or namespace):
                if isinstance(assessment, Expectation):
                    kind = "human_expectation"
                elif isinstance(assessment, Feedback):
                    kind = "human_feedback"
                else:
                    continue
            elif namespace and isinstance(assessment, Feedback) and not human:
                kind = "judge_feedback"
            else:
                continue
            judgment = make_judgment(criterion, assessment, available)
            mode: Literal["experimental", "regular"] | None = None
            if namespace and kind == "judge_feedback":
                mode = "regular" if namespace[1] == "regular" else "experimental"
            original = OriginalAssessment(
                **judgment.model_dump(),
                kind=kind,
                name=assessment.name,
                assessment_id=assessment.assessment_id,
                overrides=assessment.overrides,
                active=assessment.valid is not False,
                updated_at_ms=assessment.last_update_time_ms,
                scorer_name=scorer_name if kind == "judge_feedback" else None,
                scorer_version=scorer_version,
                scorer_mode=mode,
            )
            history.append(original)
            if (
                kind == "judge_feedback"
                and scorer_name == expected_name
                and scorer_version == expected_version
                and original.active
            ):
                matching.append((original, judgment))
        originals[criterion.key] = history
        primary[criterion.key] = (
            max(
                matching,
                key=lambda pair: (
                    pair[0].updated_at_ms or 0,
                    pair[0].assessment_id or "",
                ),
            )[1]
            if matching
            else Judgment(status=absent_status)
        )
    return primary, originals


def _case_fields(trace: Trace, manifest: dict[str, Any], run_id: str) -> dict[str, Any]:
    root = next(
        (
            span
            for span in trace.data.spans
            if span.parent_id is None and span.name == SPAN_NAME
        ),
        None,
    )
    if root is None:
        raise ValueError("Missing chat root span")
    inputs, outputs = root.inputs, root.outputs
    if not isinstance(inputs, dict) or not isinstance(outputs, dict):
        raise TypeError("Missing case inputs or outputs")
    schema = trace.info.tags.get(JUDGE_INPUT_TAG)
    if schema not in (None, JUDGE_INPUT_SCHEMA):
        raise ValueError("Unsupported source judge input schema")
    sources = root.attributes.get(EVIDENCE_SOURCES_ATTRIBUTE, {})
    if not isinstance(sources, dict) or not isinstance(outputs.get("evidence"), list):
        raise TypeError("Invalid evidence")
    passages = []
    for passage in outputs["evidence"]:
        if not isinstance(passage, dict):
            raise TypeError("Invalid passage")
        position = passage.get("position")
        passages.append(
            Passage.model_validate(
                {
                    "position": position,
                    "text": passage.get("text"),
                    "source": sources.get(str(position), passage.get("source")),
                }
            )
        )
    if not root.attributes.get("chatcv.request_id"):
        raise ValueError("Missing chat request ID")
    return {
        "request_id": root.attributes["chatcv.request_id"],
        "trace_id": trace.info.trace_id,
        "started_at_ms": trace.info.request_time,
        "duration_ms": trace.info.execution_duration,
        "company": trace.info.tags.get("chatcv.company"),
        "question": inputs.get("question"),
        "answer": outputs.get("answer"),
        "passages": passages,
        "versions": CaseVersion(
            chat_model=root.attributes.get("chatcv.chat_model"),
            embedding_model=root.attributes.get("chatcv.embedding_model"),
            rag_config_fingerprint=root.attributes.get("chatcv.rag_config_fingerprint"),
            judge_input_schema=schema,
            judge_fingerprint=manifest["fingerprint"],
            judge_model=manifest["model"],
            judge_model_digest=manifest["model_digest"],
            judge_rubric_version=manifest["rubric_version"],
            judge_definition_run_id=run_id,
            judge_mode=manifest["mode"],
        ),
    }


def live_traces(client: MlflowClient, experiment_id: str) -> Iterator[Trace]:
    token = None
    while True:
        page = client.search_traces(
            experiment_ids=[experiment_id], max_results=100, page_token=token
        )
        yield from page
        if not page.token:
            return
        token = page.token


def collect_export(
    traces: Iterator[Trace],
    manifest: dict[str, Any],
    *,
    run_id: str,
    as_of: datetime,
    grace: timedelta = DEFAULT_FEEDBACK_GRACE,
    losses: TraceLosses | None = None,
) -> tuple[list[LiveCase], dict[str, Any]]:
    cases = []
    coverage = []
    seen_trace_ids = set()
    seen_request_ids = set()
    outcomes: Counter[str] = Counter()
    selections: Counter[str] = Counter()
    now_ms = int(as_of.timestamp() * 1000)
    grace_ms = grace.total_seconds() * 1000
    for trace in traces:
        info = trace.info
        tags = info.tags
        if info.trace_id in seen_trace_ids or "chatcv.outcome" not in tags:
            continue
        seen_trace_ids.add(info.trace_id)
        outcomes[tags["chatcv.outcome"]] += 1
        reason = tags.get("chatcv.selection_reason")
        if tags.get("chatcv.selected") != "true":
            known_reasons = {"sampled_out", "follow_up", "ineligible_outcome"}
            selections[reason if reason and reason in known_reasons else "unknown"] += 1
            continue
        selections["selected"] += 1

        # The grace period begins when the request finished, not when it started.
        end_ms = info.request_time + (info.execution_duration or 0)
        absent: Literal["pending", "missing"] = (
            "pending" if now_ms < end_ms + grace_ms else "missing"
        )
        fields: dict[str, Any] = {}
        # A trace without complete content still belongs in the coverage denominator.
        try:
            fields = _case_fields(trace, manifest, run_id)
        except (TypeError, ValueError):
            pass
        available = {passage.position for passage in fields.get("passages", [])}
        judge, originals = _assessments(trace, manifest, available, absent)
        coverage.append(judge)
        if not fields:
            continue
        try:
            case = LiveCase(
                **fields,
                schema_version=SCHEMA_VERSION,
                original_judge=judge,
                original_assessments=originals,
            )
        except ValueError:
            continue
        if case.request_id in seen_request_ids:
            raise ValueError("Multiple live traces share a ChatCV request ID")
        seen_request_ids.add(case.request_id)
        cases.append(case)

    selected = len(coverage)
    eligible = selected + selections["sampled_out"]
    return cases, {
        "schema_version": SCHEMA_VERSION,
        "observed_at": as_of.astimezone(UTC).isoformat(),
        "feedback_grace_seconds": int(grace.total_seconds()),
        "population": {
            "observed_traces": len(seen_trace_ids),
            "observed_eligible": eligible,
            "observed_selected": selected,
            "exported_cases": len(cases),
            "total_requests": None,
            "total_eligible": None,
            "total_selected": None,
            "outcomes": dict(outcomes),
            "selection_reasons": dict(selections),
            "selection_rate": ratio(selected, eligible, "observed_eligible"),
        },
        "trace_losses": {
            "observed_selected_without_exportable_case": selected - len(cases),
            "app_log_counts": (losses or TraceLosses()).model_dump(),
        },
        "judge_definition_run_id": run_id,
        "judge_definition": manifest,
        "criteria": summarize(coverage, scope="observed_selected"),
    }
