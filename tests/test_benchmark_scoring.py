"""Verify offline judge scoring with real MLflow persistence and stubbed models."""

import json
from pathlib import Path
from typing import Any

import httpx
import mlflow
import pytest
import requests
from mlflow.entities import AssessmentSourceType
from mlflow.genai.datasets import get_dataset
from mlflow.genai.review_queues import list_review_queue_items

from app.modules.rag_pipeline import ChatRAGPipeline
from evaluation.benchmarking.benchmark import benchmark_reference
from evaluation.benchmarking.compare_reference_judges import INFERENCE_PARAMS
from evaluation.benchmarking.scoring import score_benchmark
from evaluation.config import load_profile
from evaluation.datasets import CASES, register_reference_dataset
from evaluation.judges.facts import (
    FACT_PROMPTS,
    FACT_SCHEMA,
    LEGACY_SCHEMA,
    registry_name,
)


@pytest.mark.parametrize("schema_version", [FACT_SCHEMA, LEGACY_SCHEMA])
def test_score_saved_outputs_with_pinned_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema_version: str
) -> None:
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'tracking.db'}",
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
        "MLFLOW_MODEL_CATALOG_URI": "",
        "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "false",
        "MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION": "true",
        "MLFLOW_GENAI_EVAL_MAX_WORKERS": "1",
        "MLFLOW_SCORER_MAX_WORKERS": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    }.items():
        monkeypatch.setenv(name, value)
    mlflow.tracing.reset()
    experiment_id = mlflow.set_experiment("Score test").experiment_id
    try:
        _check_scoring(tmp_path, monkeypatch, experiment_id, schema_version)
    finally:
        mlflow.set_experiment(experiment_id="0")
        mlflow.tracing.reset()


def _check_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    experiment_id: str,
    schema_version: str,
) -> None:
    client = mlflow.MlflowClient()
    structured = schema_version == FACT_SCHEMA
    prompts = (
        FACT_PROMPTS
        if structured
        else {
            "retrieval_judge": "Evaluate retrieval using {{ inputs }}.",
            "answer_judge": "Evaluate {{ outputs }} against {{ expectations }}.",
        }
    )
    model = "ollama:/test:local"
    digest = "validated-digest"
    endpoint = "http://127.0.0.1:11434/v1/chat/completions"
    versions = {}
    for role, prompt in prompts.items():
        name = registry_name(
            role, prompt, model, digest, endpoint, INFERENCE_PARAMS, schema_version
        )
        registered = mlflow.genai.make_judge(
            name=name,
            instructions=prompt,
            model=model,
            feedback_value_type=dict[str, str] if structured else list[str],
            inference_params=INFERENCE_PARAMS,
            base_url=endpoint,
        ).register(name=name, experiment_id=experiment_id)
        versions[name] = registered.scorer_version
        # A newer definition under the same name must not affect replay.
        mlflow.genai.make_judge(
            name=name,
            instructions="Changed instructions {{ inputs }}",
            model=model,
        ).register(name=name, experiment_id=experiment_id)
    with mlflow.start_run(experiment_id=experiment_id) as validation:
        judge_run_id = validation.info.run_id
        mlflow.set_tags({"chatcv.kind": "judge", "chatcv.split": "validation"})
        if structured:
            mlflow.set_tag("chatcv.judge_schema", schema_version)
        mlflow.log_params(
            {"model": model, "model_digest": digest, "ollama_endpoint": endpoint}
        )
        mlflow.log_metric("human_agreement.answer_by_fact.rate", 1)
        mlflow.log_dict(prompts, "judge_prompts.json")
        mlflow.log_dict(versions, "registered_judges.json")

    source = json.loads(CASES.read_text())[0]
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            [
                {**source, "case_id": key, "question": f"Question {key}?"}
                for key in ("valid", "bad-label", "judge-error", "failed-generation")
            ]
        )
    )
    dataset_id = register_reference_dataset(
        "scoring set", experiment_id, cases_path=cases_path
    )
    _, settings = load_profile()
    questions = []

    def answer(self: ChatRAGPipeline, question: str) -> dict[str, Any]:
        questions.append(question)
        return {
            "completed": "failed-generation" not in question,
            "answer": {"answer": "Saved response: " + question},
            "sources": [],
        }

    monkeypatch.setattr(ChatRAGPipeline, "get_completion", answer)
    benchmark_id = benchmark_reference(
        dataset_id, settings, experiment_id, "scoring test", sweep_id="test-sweep"
    )
    manifest = json.loads(
        Path(client.download_artifacts(benchmark_id, "benchmark.json")).read_text()
    )
    judge_calls = []

    def reply(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = str(payload["messages"])
        assert "failed-generation" not in prompt
        assert "Changed instructions" not in prompt
        judge_calls.append(prompt)
        retrieval = "Evaluate retrieval" in prompt
        if structured:
            schema = payload["response_format"]["json_schema"]["schema"]["$defs"][
                "FactVerdicts"
            ]
            fields = (
                {"F1"}
                if retrieval
                else {"F1", "unsupported_claims", "information_gaps"}
            )
            assert set(schema["required"]) == fields
            assert schema["additionalProperties"] is False
        if retrieval:
            labels = ["F1=missing"]
        elif "judge-error" in prompt:
            return 400, {"error": "Controlled judge request failure"}
        else:
            assert "Saved response:" in prompt
            labels = [
                "F1=unknown" if "bad-label" in prompt else "F1=correct",
                "unsupported_claims=none",
                "information_gaps=n/a",
            ]
        result: list[str] | dict[str, str] = labels
        if structured:
            result = dict(label.split("=", 1) for label in labels)
            if not retrieval and "bad-label" in prompt:
                # Reproduce the original failure: the case-level fields alone.
                del result["F1"]
        return 200, {
            "id": "test-response",
            "object": "chat.completion",
            "created": 0,
            "model": "test:local",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({"result": result, "rationale": "Test."}),
                    },
                }
            ],
        }

    def complete(**kwargs: Any) -> requests.Response:
        status, payload = reply(kwargs["json"])
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(payload).encode()
        return response

    def structured_complete(
        self: httpx.Client, url: str, **kwargs: Any
    ) -> httpx.Response:
        status, payload = reply(kwargs["json"])
        return httpx.Response(status, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr(requests, "post", complete)
    if structured:
        monkeypatch.setattr(httpx.Client, "post", structured_complete)
    report_path = tmp_path / "scores.json"
    with pytest.raises(ValueError, match="exact Ollama model digest"):
        score_benchmark(
            benchmark_id,
            judge_run_id,
            report_path,
            experiment_id=experiment_id,
            installed_models={"test:local": "changed-digest"},
        )
    assert not judge_calls
    score_id = score_benchmark(
        benchmark_id,
        judge_run_id,
        report_path,
        experiment_id=experiment_id,
        installed_models={"test:local": digest},
    )
    assert len(questions) == 4
    report = json.loads(report_path.read_text())
    assert report["registered_judges"] == versions
    assert report["failed_generation"][0]["case_id"] == "failed-generation"
    assert report["summary"]["answer_by_fact"] == {
        "applicable": 3,
        "valid": 1,
        "invalid_or_missing": 2,
        "positive": 1,
        "rate": 1,
        "coverage": pytest.approx(1 / 3),
    }
    by_id = {case["case_id"]: case for case in report["cases"]}
    invalid = by_id["bad-label"]["comparisons"]["answer_by_fact"]["answer_f1"]
    assert invalid == {
        "judge": None if structured else "unknown",
        "status": "invalid_or_missing",
    }
    if structured:
        assert "Field required" in by_id["bad-label"]["errors"]["answer_judge"]
    assert by_id["judge-error"]["errors"]["answer_judge"]
    score_run = client.get_run(score_id)
    assert score_run.data.tags["chatcv.sweep"] == "test-sweep"
    assert score_run.data.params["vectorstore.retrieval_k"] == "8"
    assert score_run.data.metrics["benchmark.mean_context_chars"] == 0
    assert score_run.data.tags["chatcv.source_run_id"] == benchmark_id
    assert score_run.data.metrics["judge_contract.issue_cases"] == 2
    assert not any(key.startswith("human_agreement.") for key in score_run.data.metrics)
    assert all(
        str(item.status).lower() == "pending"
        for item in list_review_queue_items(manifest["queue_id"])
    )
    for case in report["cases"]:
        trace = client.get_trace(case["trace_id"], display=False)
        feedback = trace.search_assessments(type="feedback")
        model_feedback = [
            f
            for f in feedback
            if f.source.source_type == AssessmentSourceType.LLM_JUDGE
        ]
        assert any(
            f.name == "retrieval_f1" and f.value == "missing" for f in model_feedback
        )
        assert not any(
            f.source.source_type == AssessmentSourceType.HUMAN for f in feedback
        )
    assert "judge_scores.json" in {
        item.path for item in client.list_artifacts(score_id)
    }

    dataset = get_dataset(dataset_id=dataset_id)
    record = dataset.to_df().to_dict("records")[0]
    record["expectations"]["expected_facts"]["F1"] = "Changed reference"
    dataset.merge_records([record])
    calls = len(judge_calls)
    with pytest.raises(ValueError, match="reference or corpus changed"):
        score_benchmark(
            benchmark_id,
            judge_run_id,
            tmp_path / "drift.json",
            experiment_id=experiment_id,
            installed_models={"test:local": digest},
        )
    assert len(judge_calls) == calls
