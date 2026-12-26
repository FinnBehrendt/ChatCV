"""Exercise the native evaluation workflow without a model server."""

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import mlflow
import pytest
from mlflow.genai.datasets import get_dataset


def test_retrieval_sweep_preview(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.sweep",
            "--multirun",
            "--config-name",
            "retrieval-18",
            "preview=true",
            f"hydra.sweep.dir={tmp_path}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    for size in (1000, 600):
        for k in (8, 2):
            assert result.stdout.count(f"{size} chars, k={k}, overlap=200") == 1


@pytest.mark.parametrize(
    "override", ["+llm.top_p=0.1", "+retrival_k=2", "preview=maybe"]
)
def test_sweep_rejects_invalid_overrides(tmp_path: Path, override: str) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.sweep",
            "--multirun",
            f"hydra.sweep.dir={tmp_path}",
            override,
            *([] if override.startswith("preview=") else ["preview=true"]),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "ValidationError" in result.stderr
    assert override.split("=")[0].lstrip("+") in result.stderr


@pytest.fixture
def tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
    monkeypatch.setenv("MLFLOW_SCORER_MAX_WORKERS", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'tracking.db'}")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "0")
    mlflow.tracing.reset()
    experiment = mlflow.set_experiment("ChatCV - Evaluation")
    try:
        yield experiment.experiment_id
    finally:
        mlflow.set_experiment(experiment_id="0")
        mlflow.tracing.reset()


def test_invalid_judge_stops_sweep_before_generation(
    tracking: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf

    from evaluation import sweep
    from evaluation.benchmarking import benchmark
    from evaluation.config import DEFAULT_PROFILE

    with mlflow.start_run(experiment_id=tracking) as run:
        wrong_run = run.info.run_id
    cfg = OmegaConf.merge(
        OmegaConf.load(DEFAULT_PROFILE),
        {
            "dataset_id": "unused",
            "judge_run_id": wrong_run,
            "preview": False,
            "review_cases": [],
        },
    )
    monkeypatch.setattr(
        HydraConfig,
        "get",
        lambda: OmegaConf.create({"runtime": {"output_dir": str(tmp_path)}}),
    )
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(sweep, "installed_models", lambda endpoint: {})
    generate = Mock(side_effect=AssertionError("Benchmark started before validation"))
    monkeypatch.setattr(benchmark, "benchmark_reference", generate)
    with pytest.raises(ValueError, match="judge validation run"):
        sweep.main(cfg)
    generate.assert_not_called()


def test_benchmark_rejects_missing_models_and_unknown_review_cases(
    tracking: str,
) -> None:
    from evaluation.benchmarking.benchmark import benchmark_reference
    from evaluation.config import load_profile
    from evaluation.datasets import register_reference_dataset

    name, settings = load_profile()
    dataset = register_reference_dataset("demo-v1", tracking)
    with pytest.raises(ValueError, match="chat and embedding models"):
        benchmark_reference(dataset, settings, tracking, name, model_digests={})
    with pytest.raises(ValueError, match="Unknown review cases"):
        benchmark_reference(
            dataset, settings, tracking, name, review_cases=("unknown",)
        )


def test_register_reference_is_repeatable_and_keeps_expectations_out_of_inputs(
    tracking: str,
) -> None:
    from evaluation.datasets import register_reference_dataset

    dataset_id = register_reference_dataset("demo-v1", tracking)
    assert register_reference_dataset("demo-v1", tracking) == dataset_id
    dataset = get_dataset(dataset_id=dataset_id)
    records = dataset.to_df().to_dict("records")
    assert len(records) == 20
    first = next(
        r for r in records if r["inputs"]["case_id"] == "cv-deployment-time-01"
    )
    assert set(first["inputs"]) == {"case_id", "question"}
    assert not first["outputs"]
    assert first["expectations"]["expected_facts"] == {
        "F1": "The candidate reduced deployment time by 75 percent through CI/CD pipelines."
    }
    assert first["expectations"]["answerability"] == "full"
    assert dataset.tags["chatcv.dataset_role"] == "reference"
    first["expectations"]["answerability"] = "partial"
    dataset.merge_records([first])
    with pytest.raises(ValueError, match="release differs"):
        register_reference_dataset("demo-v1", tracking)
    assert (
        next(
            r
            for r in get_dataset(dataset_id=dataset_id).to_df().to_dict("records")
            if r["inputs"]["case_id"] == "cv-deployment-time-01"
        )["expectations"]["answerability"]
        == "partial"
    )


def test_benchmark_uses_real_rag_and_keeps_reviews_separate_per_run(
    tracking: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlflow.genai.review_queues import (
        add_items_to_review_queue,
        list_review_queue_items,
        remove_items_from_review_queue,
    )

    from app.modules import model_provider
    from evaluation.benchmarking.benchmark import (
        benchmark_reference,
        export_benchmark_review,
    )
    from evaluation.config import load_profile
    from evaluation.datasets import CASES, register_reference_dataset

    case = json.loads(CASES.read_text())[0]
    case["expected_facts"] = ["REFERENCE_ONLY_FACT_NOT_IN_CV"]
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([case]))
    dataset_id = register_reference_dataset("one-case", tracking, cases_path=cases)
    dataset = get_dataset(dataset_id=dataset_id)
    saved = dataset.to_df().to_dict("records")[0]
    saved["outputs"] = "CACHED ANSWER THAT MUST NOT REPLACE NEW GENERATION"
    dataset.merge_records([saved])
    _, settings = load_profile()
    settings.llm.provider = "openai_compatible"
    settings.llm.base_url = "http://models.invalid/v1"
    settings.embedding.provider = "openai_compatible"
    settings.embedding.base_url = "http://models.invalid/v1"
    settings.embedding.chunk_size = 600
    settings.embedding.chunk_overlap = 50
    settings.vectorstore.retrieval_k = 1
    questions = []
    prompts = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path == "/v1/embeddings":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"index": i, "embedding": [1.0, 0.0], "object": "embedding"}
                        for i, _ in enumerate(payload["input"])
                    ],
                },
            )
        assert request.url.path == "/v1/chat/completions"
        assert "REFERENCE_ONLY_FACT_NOT_IN_CV" not in str(payload["messages"])
        questions.append(payload["messages"][-1]["content"])
        prompts.append(payload["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "id": "answer",
                "object": "chat.completion",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Deployment time fell by 75%.",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    chat_model = model_provider.ChatOpenAI
    embeddings = model_provider.OpenAIEmbeddings
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(
            model_provider,
            "ChatOpenAI",
            lambda **kw: chat_model(http_client=client, **kw),
        )
        monkeypatch.setattr(
            model_provider,
            "OpenAIEmbeddings",
            lambda **kw: embeddings(http_client=client, **kw),
        )
        first = benchmark_reference(
            dataset_id, settings, tracking, "profile-a", review_cases=(case["case_id"],)
        )
        settings.vectorstore.retrieval_k = 2
        second = benchmark_reference(dataset_id, settings, tracking, "profile-b")
    assert questions == [case["question"], case["question"]]
    store = mlflow.MlflowClient()
    manifests = [
        json.loads(Path(store.download_artifacts(r, "benchmark.json")).read_text())
        for r in [first, second]
    ]
    assert manifests[0]["queue_id"] != manifests[1]["queue_id"]
    assert manifests[0]["index_id"] == manifests[1]["index_id"]
    for manifest, prompt in zip(manifests, prompts, strict=True):
        assert (
            manifest["index_id"]
            == store.get_run(manifest["run_id"]).data.params["index_id"]
        )
        items = list_review_queue_items(manifest["queue_id"])
        assert len(items) == 1 and str(items[0].status).lower() == "pending"
        trace = store.get_trace(items[0].item_id, display=False)
        root = trace.data.spans[0]
        if manifest["run_id"] == first:
            assert trace.info.tags["chatcv.review_case"] == case["case_id"]
        assert root.outputs["answer"] == "Deployment time fell by 75%."
        k = 1 if manifest["run_id"] == first else 2
        assert root.inputs["configuration"]["vectorstore"]["retrieval_k"] == k
        texts = [item.split(": ", 1)[1] for item in root.outputs["evidence"]]
        assert len(texts) == k
        context = "\n\n".join(texts)
        assert root.outputs["context"] == context
        assert root.outputs["context_chars"] == len(context)
        assert context in prompt
        for passage, text in zip(root.outputs["passages"], texts, strict=True):
            assert passage["source"] == "cv"
            assert passage["page"] in (1, 2)
            assert passage["end"] - passage["start"] == len(text) <= 600
            assert passage["id"][:12] in trace.info.response_preview
            assert passage["id"][:12] not in prompt
        run_configuration = {
            key: value
            for key, value in manifest["configuration"].items()
            if key not in {"source_sha256", "lockfile_sha256", "model_digests"}
        }
        run_configuration["chat"] = run_configuration.pop("llm")
        assert root.inputs["configuration"] == run_configuration
        assert root.outputs["answer"] in (trace.info.response_preview or "")
    from mlflow.entities import AssessmentSource, AssessmentSourceType
    from mlflow.genai.review_queues import set_review_queue_item_status

    first_item = list_review_queue_items(manifests[0]["queue_id"])[0]
    for name, value in {
        "retrieval_f1": "missing",
        "answer_f1": "missing",
        "unsupported_claims_detected": "none",
        "information_gaps": "n/a",
    }.items():
        mlflow.log_feedback(
            trace_id=first_item.item_id,
            name=name,
            value=value,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="test-reviewer"
            ),
        )
    set_review_queue_item_status(
        manifests[0]["queue_id"],
        item_id=first_item.item_id,
        status="complete",
        completed_by="default",
    )
    assert export_benchmark_review(first, tmp_path / "review-first.json")
    reviewed = json.loads((tmp_path / "review-first.json").read_text())["cases"][0]
    assert reviewed["passages"][0]["id"]
    assert reviewed["context"] == reviewed["evidence"][0].split(": ", 1)[1]
    assert not export_benchmark_review(second, tmp_path / "review-second.json")
    second_queue = manifests[1]["queue_id"]
    remove_items_from_review_queue(second_queue, item_ids=manifests[1]["trace_ids"])
    add_items_to_review_queue(second_queue, item_ids=manifests[0]["trace_ids"])
    with pytest.raises(ValueError, match="traces differ from the benchmark manifest"):
        export_benchmark_review(second, tmp_path / "wrong-trace.json")


@pytest.mark.parametrize(
    "changes",
    [
        {"chunk_size": 0},
        {"chunk_size": 200, "chunk_overlap": 200},
        {"chunk_overlap": -1},
    ],
)
def test_invalid_chunk_settings_are_rejected(changes: dict[str, Any]) -> None:
    from app.config import EmbeddingConfig

    with pytest.raises(ValueError):
        EmbeddingConfig(**changes)


def test_controlled_cases_keep_the_source_and_declared_splits(
    tracking: str, tmp_path: Path
) -> None:
    import hashlib

    from mlflow.entities import AssessmentSource, AssessmentSourceType
    from mlflow.genai.review_queues import (
        list_review_queue_items,
        set_review_queue_item_status,
    )

    from evaluation.benchmarking.benchmark import export_benchmark_review
    from evaluation.datasets import CASES, RESUME, prepare_judge_review

    cases = json.loads(CASES.read_text())
    for case in cases:
        case.update(
            {
                "answer": f"Original {case['case_id']}",
                "evidence": ["Page 1: academic facts", "Page 2: technical skills"],
                "trace_id": f"original-{case['case_id']}",
                "configuration": {
                    "resume_sha256": hashlib.sha256(RESUME.read_bytes()).hexdigest()
                },
                "review_status": "complete",
                "validation_errors": [],
            }
        )
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"review_complete": True, "cases": cases}))
    before = source.read_bytes()
    run_id = prepare_judge_review(source, tracking)
    assert source.read_bytes() == before
    client = mlflow.MlflowClient()
    manifest = json.loads(
        Path(client.download_artifacts(run_id, "benchmark.json")).read_text()
    )
    assert (
        len(manifest["splits"]["calibration"])
        == len(manifest["splits"]["validation"])
        == 6
    )
    items = list_review_queue_items(manifest["queue_id"])
    assert len(items) == 12
    controls = []
    for item in items:
        trace = client.get_trace(item.item_id, display=False)
        root = trace.data.spans[0]
        assert not trace.search_assessments(type="feedback")
        if trace.info.tags["chatcv.result_kind"] == "unchanged_control":
            controls.append(root.inputs["case_id"])
            assert (
                root.outputs["answer"] == f"Original {root.inputs['origin']['case_id']}"
            )
        if root.inputs["case_id"] == "judge-review-09":
            assert root.outputs["evidence"] == ["Page 1: academic facts"]
        if root.inputs["split"] != "calibration":
            continue
        values = {
            "unsupported_claims_detected": "none",
            "information_gaps": (
                "n/a" if root.inputs["answerability"] == "full" else "appropriate"
            ),
        }
        for number in range(1, len(root.inputs["expected_facts"]) + 1):
            values.update(
                {f"retrieval_f{number}": "found", f"answer_f{number}": "correct"}
            )
        for name, value in values.items():
            mlflow.log_feedback(
                trace_id=item.item_id,
                name=name,
                value=value,
                source=AssessmentSource(
                    source_type=AssessmentSourceType.HUMAN, source_id="test-reviewer"
                ),
            )
        set_review_queue_item_status(
            manifest["queue_id"],
            item_id=item.item_id,
            status="complete",
            completed_by="default",
        )
    assert set(controls) == {"judge-review-07", "judge-review-08"}
    calibration = tmp_path / "calibration.json"
    assert export_benchmark_review(run_id, calibration, split="calibration")
    assert len(json.loads(calibration.read_text())["cases"]) == 6
    assert not export_benchmark_review(
        run_id, tmp_path / "validation.json", split="validation"
    )
