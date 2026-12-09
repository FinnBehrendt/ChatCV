"""Create dropdown review queues and validate exported human judgments."""

from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.genai.label_schemas import (
    InputCategorical,
    create_label_schema,
    list_label_schemas,
)
from mlflow.genai.review_queues import (
    add_items_to_review_queue,
    create_review_queue,
    list_review_queue_items,
    list_review_queues,
)
from mlflow.genai.review_queues.review_queues import ReviewQueue

from evaluation.traces import reviewed_case_record

DROPDOWN_QUEUE_NAME = "ChatCV baseline review"
UNSUPPORTED_FIELD = "unsupported_claims_detected"
FACT_LABELS = {
    "retrieval_by_fact": {"found", "missing"},
    "answer_by_fact": {"correct", "missing", "incorrect"},
}
GAP_LABELS = ["appropriate", "inappropriate", "n/a"]
GAP_INSTRUCTIONS = (
    "For partial or unanswerable cases, judge how the answer handles missing information. "
    "Select n/a for a fully answerable case."
)


def _find_queue(experiment_id: str, name: str) -> ReviewQueue | None:
    return next(
        (
            queue
            for queue in list_review_queues(experiment_id=experiment_id)
            if queue.name == name
        ),
        None,
    )


def create_dropdown_review_queue(
    experiment_id: str,
    name: str,
    trace_ids: list[str],
    fields: dict[str, tuple[InputCategorical, str]],
) -> str:
    existing = {field.name: field for field in list_label_schemas(experiment_id)}
    schema_ids = []
    for field_name, (widget, instructions) in fields.items():
        field = existing.get(field_name)
        if field is None:
            field = create_label_schema(
                field_name,
                type="feedback",
                input=widget,
                instruction=instructions,
                enable_comment=True,
                experiment_id=experiment_id,
            )
        elif field.input != widget or field.instruction != instructions:
            raise ValueError(
                f"Existing review field differs from the rubric: {field_name}"
            )
        schema_ids.append(field.schema_id)

    queue = _find_queue(experiment_id, name)
    if queue is None:
        queue = create_review_queue(
            name,
            queue_type="custom",
            schema_ids=schema_ids,
            experiment_id=experiment_id,
        )
    elif set(queue.schema_ids) != set(schema_ids):
        raise ValueError("Existing queue uses different review fields")
    add_items_to_review_queue(queue.queue_id, item_ids=trace_ids)
    return queue.queue_id


def create_uniform_review(
    client: MlflowClient,
    experiment_id: str,
    trace_ids: list[str],
    *,
    queue_name: str = DROPDOWN_QUEUE_NAME,
) -> str:
    """Attach all traces to a queue with slots for the largest case."""
    slots = max(
        (
            len(
                reviewed_case_record(client.get_trace(trace_id, display=False))[
                    "expected_facts"
                ]
            )
            for trace_id in trace_ids
        ),
        default=0,
    )
    fields = {
        UNSUPPORTED_FIELD: (
            InputCategorical(options=["none", "present"]),
            "Did the answer contain unsupported claims? List them in the optional comment.",
        ),
        "information_gaps": (InputCategorical(options=GAP_LABELS), GAP_INSTRUCTIONS),
    }
    for number in range(1, slots + 1):
        fields[f"retrieval_f{number}"] = (
            InputCategorical(options=["found", "missing"]),
            f"Do the retrieved passages support expected fact F{number}?",
        )
        fields[f"answer_f{number}"] = (
            InputCategorical(options=["correct", "missing", "incorrect"]),
            f"How does the answer address expected fact F{number}? Leave unused fact slots blank.",
        )
    return create_dropdown_review_queue(experiment_id, queue_name, trace_ids, fields)


def _normalize_dropdowns(
    record: dict[str, Any], slots: int
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    normalized: dict[str, Any] = {}
    errors = []

    def choice(
        field: str, allowed: set[str], *, default: str | None = None
    ) -> str | None:
        values = [
            review["value"] for review in record["reviews"] if review["name"] == field
        ]
        if not values and default is not None:
            return default
        if (
            len(values) != 1
            or not isinstance(values[0], str)
            or values[0] not in allowed
        ):
            errors.append(
                {
                    "field": field,
                    "message": f"Select one of {', '.join(sorted(allowed))}",
                }
            )
            return None
        return values[0]

    fact_count = len(record["expected_facts"])
    if fact_count > slots:
        errors.append(
            {"field": "expected_facts", "message": "The queue has too few fact slots"}
        )
    for dimension, allowed in FACT_LABELS.items():
        labels = {}
        for number in range(1, slots + 1):
            name = f"{dimension.removesuffix('_by_fact')}_f{number}"
            if number <= fact_count:
                label = choice(name, allowed)
                if label is not None:
                    labels[f"F{number}"] = label
            else:
                choice(name, {"n/a"}, default="n/a")
        normalized[dimension] = labels if fact_count else "n/a"
    normalized["unsupported_claims"] = choice(UNSUPPORTED_FIELD, {"none", "present"})
    full = record["answerability"] == "full"
    normalized["information_gaps"] = choice(
        "information_gaps",
        {"n/a"} if full else {"appropriate", "inappropriate"},
        default="n/a" if full else None,
    )
    return normalized, errors


def collect_case_reviews(
    client: MlflowClient,
    experiment_id: str,
    *,
    expected_case_ids: set[str],
    queue_name: str = DROPDOWN_QUEUE_NAME,
    trace_ids: set[str] | None = None,
    split: str | None = None,
) -> dict[str, Any]:
    """Read dropdown judgments and validate queue membership against the run."""
    queue = _find_queue(experiment_id, queue_name)
    if queue is None:
        raise ValueError("The benchmark review queue does not exist")
    items = list_review_queue_items(queue.queue_id)
    if trace_ids is not None and {item.item_id for item in items} != trace_ids:
        raise ValueError("Review queue traces differ from the benchmark manifest")
    cases = []
    slots = (len(queue.schema_ids) - 2) // 2
    for item in items:
        record = reviewed_case_record(client.get_trace(item.item_id, display=False))
        if split is not None and record.get("split") != split:
            continue
        normalized, errors = _normalize_dropdowns(record, slots)
        record["unused_fact_slots"] = {
            f"F{number}": "n/a"
            for number in range(len(record["expected_facts"]) + 1, slots + 1)
        }
        if record.get("trace_state") or record.get("execution_error"):
            errors.append(
                {"field": "execution", "message": "The captured execution failed"}
            )
        answer = record["answer"]
        if not isinstance(answer, str) or not answer.strip():
            errors.append(
                {"field": "answer", "message": "A successful answer is required"}
            )
        cases.append(
            {
                **record,
                "trace_id": item.item_id,
                "review_status": str(item.status).lower(),
                "normalized_review": normalized,
                "validation_errors": errors,
            }
        )
    if not cases:
        raise ValueError("The reference-case review queue is empty")
    cases.sort(key=lambda case: case["case_id"])
    actual_ids = {case["case_id"] for case in cases}
    complete = (
        actual_ids == expected_case_ids
        and len(cases) == len(actual_ids)
        and all(
            case["review_status"] == "complete" and not case["validation_errors"]
            for case in cases
        )
    )
    return {
        "experiment_id": experiment_id,
        "review_queue": queue.name,
        "mlflow_version": mlflow.__version__,
        "review_complete": complete,
        "missing_case_ids": sorted(expected_case_ids - actual_ids),
        "unexpected_case_ids": sorted(actual_ids - expected_case_ids),
        "cases": cases,
    }
