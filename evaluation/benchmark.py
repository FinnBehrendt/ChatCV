"""Capture real ChatCV answers and benchmark native MLflow datasets."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import mlflow
from mlflow import MlflowClient
from mlflow.genai.datasets import get_dataset
from mlflow.genai.scorers import scorer

from evaluation.datasets import reference_hash
from evaluation.reference_review import collect_case_reviews, create_uniform_review
from evaluation.reports import write_report

if TYPE_CHECKING:
    from mlflow.entities import LiveSpan

    from app.config import AppConfig
    from app.modules.rag_pipeline import ChatRAGPipeline

CASE_TAG = "chatcv.reference_case_id"


class ReferenceCase(TypedDict):
    case_id: str
    answerability: Literal["full", "partial", "none"]
    question: str
    expected_facts: list[str]
    expected_evidence: list[str]
    expected_gap: str | None


def _configuration(settings: "AppConfig") -> dict[str, Any]:
    return {
        "resume_sha256": hashlib.sha256(
            Path(settings.data.cv_path).read_bytes()
        ).hexdigest(),
        "candidate": settings.candidate.name,
        "chat_system_prompt": (settings.model_extra or {}).get("chat_system_prompt"),
        "chat": settings.llm.model_dump(exclude={"base_url"}),
        "embedding": settings.embedding.model_dump(exclude={"base_url"}),
        "vectorstore": settings.vectorstore.model_dump(exclude={"persist_directory"}),
        "ollama": settings.ollama.model_dump(exclude={"models"}),
    }


def _capture(
    pipeline: "ChatRAGPipeline",
    case: ReferenceCase,
    span: "LiveSpan",
    configuration: dict[str, Any],
) -> dict[str, Any]:
    facts = (
        "\n\n".join(f"F{n}. {fact}" for n, fact in enumerate(case["expected_facts"], 1))
        or "None."
    )
    gap = case.get("expected_gap") or "Fully answerable. Select n/a."
    mlflow.update_current_trace(
        tags={CASE_TAG: case["case_id"], "chatcv.result_kind": "generated"},
        request_preview=f"**Question**\n\n{case['question']}\n\n**Expected facts**\n\n{facts}\n\n**Information gap**\n\n{gap}",
    )
    span.set_inputs({**case, "configuration": configuration})
    try:
        result = pipeline.get_completion(case["question"])
        answer = result["answer"]["answer"]
        if not result["completed"]:
            raise RuntimeError(answer)
        evidence = []
        for source in result["sources"]:
            page = source.metadata.get("page")
            label = f"Page {page + 1}" if isinstance(page, int) else "Resume"
            evidence.append(f"{label}: {source.page_content}")
    except Exception as error:
        span.set_outputs({"answer": None, "evidence": [], "error": str(error)})
        mlflow.update_current_trace(response_preview=f"**Execution failed**\n\n{error}")
        raise
    output = {"answer": answer, "evidence": evidence}
    span.set_outputs(output)
    sources = "\n\n".join(evidence) or "No passages retrieved."
    mlflow.update_current_trace(
        response_preview=f"**Answer**\n\n{answer}\n\n**Retrieved sources**\n\n{sources}"
    )
    return output


@scorer
def execution_success(outputs: Any) -> bool:
    return isinstance(outputs, dict) and bool(outputs.get("answer"))


def benchmark_reference(
    dataset_id: str,
    settings: "AppConfig",
    experiment_id: str,
    profile_name: str,
    *,
    model_digests: dict[str, str] | None = None,
) -> str:
    """Predict fresh answers even when a dataset contains earlier saved outputs."""
    from app.modules.rag_pipeline import ChatRAGPipeline
    from evaluation.config import execution_identity

    dataset = get_dataset(dataset_id=dataset_id)

    records = dataset.to_df().to_dict("records")
    tags = dataset.tags or {}
    if tags.get("chatcv.dataset_role") != "reference":
        raise ValueError("Select a registered reference dataset for a new benchmark")
    if tags.get("chatcv.records_sha256") != reference_hash(records):
        raise ValueError("Reference dataset changed; register a new release")
    resume_sha = hashlib.sha256(Path(settings.data.cv_path).read_bytes()).hexdigest()
    if tags.get("chatcv.resume_sha256") != resume_sha:
        raise ValueError("Dataset corpus identity does not match the configured CV")
    cases: dict[str, ReferenceCase] = {}
    for row in records:
        inputs, expected = row["inputs"], row["expectations"]
        facts = expected["expected_facts"]
        case_id = inputs["case_id"]
        if case_id in cases:
            raise ValueError("Dataset has duplicate case IDs")
        cases[case_id] = ReferenceCase(
            case_id=case_id,
            question=inputs["question"],
            answerability=expected["answerability"],
            expected_facts=list(facts.values()),
            expected_evidence=expected["expected_evidence"],
            expected_gap=expected.get("expected_gap") or None,
        )
    if not cases:
        raise ValueError("Dataset has no reference cases")

    mlflow.set_experiment(experiment_id=experiment_id)
    client = MlflowClient()
    identity = execution_identity(settings)
    identity["model_digests"] = model_digests or {}
    with TemporaryDirectory(prefix="chatcv-benchmark-") as temporary:
        isolated = settings.model_copy(deep=True)
        work = Path(temporary)
        (work / "about.txt").touch()
        isolated.data.about_me_path = str(work / "about.txt")
        isolated.data.vector_db_path = str(work / "index")
        pipeline = ChatRAGPipeline(isolated)
        configuration = _configuration(isolated)

        @mlflow.trace(name="ChatCV answer", span_type="CHAIN")
        def predict_fn(
            case_id: str, question: str, **saved_fields: Any
        ) -> dict[str, Any]:
            if question != cases[case_id]["question"]:
                raise ValueError("Dataset question changed during evaluation")
            span = mlflow.get_current_active_span()
            if span is None:
                raise RuntimeError("MLflow prediction trace is unavailable")
            return _capture(pipeline, cases[case_id], span, configuration)

        with mlflow.start_run(
            experiment_id=experiment_id, run_name=profile_name
        ) as run:
            run_id = run.info.run_id
            mlflow.set_tags(
                {"chatcv.kind": "benchmark", "chatcv.reference_dataset_id": dataset_id}
            )
            mlflow.log_dict(identity, "configuration.json")
            mlflow.log_artifact(settings.data.cv_path, "corpus")
            result = mlflow.genai.evaluate(
                data=dataset, predict_fn=predict_fn, scorers=[execution_success]
            )
            records = (
                result.result_df.to_dict("records")
                if result.result_df is not None
                else []
            )
            trace_ids = [record["trace_id"] for record in records]
            mlflow.flush_trace_async_logging()
            if len(trace_ids) != len(cases):
                raise RuntimeError("Benchmark did not produce one trace per case")
            queue_name = f"Review {profile_name} {run_id[:8]}"
            queue_id = create_uniform_review(
                client, experiment_id, trace_ids, queue_name=queue_name
            )
            manifest = {
                "run_id": run_id,
                "experiment_id": experiment_id,
                "reference_dataset_id": dataset_id,
                "queue_id": queue_id,
                "queue_name": queue_name,
                "case_ids": sorted(cases),
                "trace_ids": trace_ids,
                "configuration": identity,
            }
            mlflow.log_dict(manifest, "benchmark.json")
            mlflow.set_tags({"chatcv.review_queue": queue_name})
            durations = [
                client.get_trace(trace_id, display=False).info.execution_duration
                for trace_id in trace_ids
            ]
            latencies = [duration for duration in durations if duration is not None]
            mlflow.log_metrics(
                {
                    "benchmark.cases": len(cases),
                    "benchmark.mean_latency_ms": (
                        sum(latencies) / len(latencies) if latencies else 0
                    ),
                }
            )
    return run_id


def export_benchmark_review(
    run_id: str, destination: Path, *, split: str | None = None
) -> bool:
    if destination.exists():
        raise ValueError("Choose an unused export path")
    client = MlflowClient()
    manifest = json.loads(
        Path(client.download_artifacts(run_id, "benchmark.json")).read_text()
    )
    expected = set(manifest["case_ids"])
    if split is not None:
        if split not in manifest.get("splits", {}):
            raise ValueError(
                "This review run has no declared calibration/validation split"
            )
        expected = set(manifest["splits"][split])
    exported = collect_case_reviews(
        client,
        manifest["experiment_id"],
        expected_case_ids=expected,
        queue_name=manifest["queue_name"],
        trace_ids=set(manifest["trace_ids"]),
        split=split,
    )
    exported["benchmark_run_id"] = run_id
    exported["reference_dataset_id"] = manifest.get("reference_dataset_id")
    if split is not None:
        exported["split"] = split
    write_report(destination, exported)
    complete = bool(exported["review_complete"])
    if complete:
        labels = [c["normalized_review"] for c in exported["cases"]]
        for dimension, positive in [
            ("retrieval_by_fact", "found"),
            ("answer_by_fact", "correct"),
            ("unsupported_claims", "none"),
            ("information_gaps", "appropriate"),
        ]:
            values = [
                label
                for case in labels
                for label in (
                    case[dimension].values()
                    if isinstance(case[dimension], dict)
                    else [] if case[dimension] == "n/a" else [case[dimension]]
                )
            ]
            prefix = f"human_quality.{split + '.' if split else ''}{dimension}"
            client.log_metric(run_id, f"{prefix}.applicable", len(values))
            if values:
                client.log_metric(
                    run_id,
                    f"{prefix}.rate",
                    sum(v == positive for v in values) / len(values),
                )
    return complete
