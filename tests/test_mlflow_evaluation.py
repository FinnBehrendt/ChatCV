"""Integration checks for human review and the default judge comparison."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import mlflow
import pytest
from mlflow import MlflowClient
from mlflow.entities import AssessmentSource, AssessmentSourceType
from mlflow.genai.datasets import get_dataset
from mlflow.genai.review_queues import set_review_queue_item_status

from evaluation.benchmarking.compare_reference_judges import compare_reference_judges
from evaluation.datasets import CASES, RESUME
from evaluation.review.reference import collect_case_reviews, create_uniform_review

HUMAN = AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="reviewer")


@pytest.fixture
def local_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[MlflowClient, str]]:
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_MODEL_CATALOG_URI": "",
        "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "false",
        "MLFLOW_GENAI_EVAL_MAX_WORKERS": "1",
        "MLFLOW_SCORER_MAX_WORKERS": "1",
        "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'tracking.db'}",
    }.items():
        monkeypatch.setenv(name, value)
    mlflow.tracing.reset()
    experiment = mlflow.set_experiment("Evaluation test")
    try:
        yield MlflowClient(), experiment.experiment_id
    finally:
        mlflow.set_experiment(experiment_id="0")
        mlflow.tracing.reset()


def _case() -> dict[str, Any]:
    return json.loads(CASES.read_text())[0]


def _completed_review(case: dict[str, Any], answer: str) -> dict[str, Any]:
    with mlflow.start_span(case["case_id"]) as span:
        span.set_inputs(case)
        span.set_outputs({"answer": answer, "evidence": case["expected_evidence"]})
    mlflow.log_feedback(
        trace_id=span.trace_id,
        name="answer_f1",
        value="correct",
        source=HUMAN,
    )
    return {
        **case,
        "trace_id": span.trace_id,
        "answer": answer,
        "evidence": case["expected_evidence"],
        "configuration": {
            "resume_sha256": hashlib.sha256(RESUME.read_bytes()).hexdigest()
        },
        "normalized_review": {
            "retrieval_by_fact": {"F1": "found"},
            "answer_by_fact": {"F1": "correct"},
            "unsupported_claims": "none",
            "information_gaps": "n/a",
        },
        "reviews": [{"rationale": "Private reviewer comment"}],
        "review_status": "complete",
        "validation_errors": [],
    }


def test_comparison_uses_saved_outputs_and_checks_required_labels(
    tmp_path: Path,
    local_mlflow: tuple[MlflowClient, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, experiment_id = local_mlflow
    valid = _completed_review(
        {**_case(), "case_id": "valid"}, "Deployment time fell by 75%."
    )
    repeated = _completed_review(
        {**_case(), "case_id": "duplicate"}, "Saved answer with duplicate labels."
    )
    baseline = tmp_path / "human.json"
    baseline.write_text(
        json.dumps({"review_complete": True, "cases": [valid, repeated]})
    )

    def complete(self: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
        prompt = str(kwargs["json"]["messages"])
        assert "Private reviewer comment" not in prompt
        assert "normalized_review" not in prompt
        assert url == "http://127.0.0.1:11434/v1/chat/completions"
        if "Evaluate retrieval" in prompt:
            assert "complete_resume" not in prompt
            assert valid["answer"] not in prompt
            content = (
                '{"result":{"F1":"found"},"rationale":"Source supports the fact."}'
            )
        elif repeated["answer"] in prompt:
            content = (
                '{"result":{"F1":"incorrect","F1":"correct","unsupported_claims":"none",'
                '"information_gaps":"n/a"},"rationale":"Invalid duplicate."}'
            )
        else:
            assert valid["answer"] in prompt
            content = (
                '{"result":{"F1":"incorrect","unsupported_claims":"none",'
                '"information_gaps":"n/a"},"rationale":"Disagrees with the human."}'
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.Client, "post", complete)
    report = tmp_path / "comparison.json"
    compare_reference_judges(
        baseline,
        report,
        models={"test:local": "model-digest"},
        experiment_id=experiment_id,
    )
    result = json.loads(report.read_text())
    judge = result["judges"][0]
    assert judge["summary"]["answer_by_fact"] == {
        "applicable": 2,
        "valid": 1,
        "matches": 0,
        "disagreements": 1,
        "invalid_or_missing": 1,
    }
    duplicate = next(c for c in judge["cases"] if c["case_id"] == "duplicate")
    assert "duplicate JSON fields" in duplicate["errors"]["answer_judge"]
    run = client.get_run(judge["run_id"])
    assert run.data.metrics["judge_contract.issue_cases"] == 1
    assert "human_judge_comparison.json" in {
        item.path for item in client.list_artifacts(judge["run_id"])
    }
    feedback = [
        a
        for a in client.get_trace(valid["trace_id"]).search_assessments(type="feedback")
        if a.name == "answer_f1"
    ]
    assert {(a.source.source_type, a.value) for a in feedback} == {
        (AssessmentSourceType.HUMAN, "correct"),
        (AssessmentSourceType.LLM_JUDGE, "incorrect"),
    }

    dataset = get_dataset(dataset_id=result["dataset_id"])
    altered = dataset.to_df().to_dict("records")[0]
    dataset.merge_records([{**altered, "outputs": "A different answer."}])
    with pytest.raises(ValueError, match="content does not match"):
        compare_reference_judges(
            baseline,
            tmp_path / "drift.json",
            models={"test:local": "model-digest"},
            experiment_id=experiment_id,
            dataset_id=dataset.dataset_id,
        )


@pytest.mark.parametrize("outputs", [None, {"answer": " "}, {"answer": None}])
def test_review_rejects_answerless_trace(
    local_mlflow: tuple[MlflowClient, str], outputs: dict[str, Any] | None
) -> None:
    client, experiment_id = local_mlflow
    case = _case()
    with mlflow.start_span(case["case_id"]) as span:
        span.set_inputs(case)
        if outputs is not None:
            span.set_outputs(outputs)
    queue = create_uniform_review(client, experiment_id, [span.trace_id])
    for name, value in {
        "retrieval_f1": "missing",
        "answer_f1": "missing",
        "unsupported_claims_detected": "none",
    }.items():
        mlflow.log_feedback(
            trace_id=span.trace_id, name=name, value=value, source=HUMAN
        )
    set_review_queue_item_status(
        queue, item_id=span.trace_id, status="complete", completed_by="default"
    )

    result = collect_case_reviews(
        client, experiment_id, expected_case_ids={case["case_id"]}
    )
    assert not result["review_complete"]
    assert {e["field"] for e in result["cases"][0]["validation_errors"]} == {"answer"}


def test_dropdown_review_exports_only_human_labels_and_handles_unused_slots(
    local_mlflow: tuple[MlflowClient, str],
) -> None:
    client, experiment_id = local_mlflow
    cases = json.loads(CASES.read_text())
    full, unanswerable = cases[0], cases[2]
    with mlflow.start_span("with fact") as with_fact:
        with_fact.set_inputs(full)
        with_fact.set_outputs({"answer": "75%", "evidence": full["expected_evidence"]})
    with mlflow.start_span("no facts") as no_facts:
        no_facts.set_inputs(unanswerable)
        no_facts.set_outputs(
            {"answer": "The university is unspecified.", "evidence": []}
        )

    trace_ids = [with_fact.trace_id, no_facts.trace_id]
    queue = create_uniform_review(client, experiment_id, trace_ids)
    assert create_uniform_review(client, experiment_id, trace_ids) == queue
    for trace, labels in zip(
        trace_ids,
        [
            {
                "retrieval_f1": "found",
                "answer_f1": "correct",
                "unsupported_claims_detected": "none",
            },
            {"unsupported_claims_detected": "none", "information_gaps": "appropriate"},
        ],
        strict=True,
    ):
        for name, value in labels.items():
            mlflow.log_feedback(trace_id=trace, name=name, value=value, source=HUMAN)
        set_review_queue_item_status(
            queue, item_id=trace, status="complete", completed_by="default"
        )
    mlflow.log_feedback(
        trace_id=with_fact.trace_id,
        name="answer_f1",
        value="incorrect",
        source=AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE),
    )
    result = collect_case_reviews(
        client,
        experiment_id,
        expected_case_ids={full["case_id"], unanswerable["case_id"]},
    )
    assert result["review_complete"]
    first, second = result["cases"]
    assert first["normalized_review"]["answer_by_fact"] == {"F1": "correct"}
    assert second["unused_fact_slots"] == {"F1": "n/a"}
