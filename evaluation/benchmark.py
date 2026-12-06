"""Capture real ChatCV answers and benchmark native MLflow datasets."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import mlflow
from langchain.chains.combine_documents.base import DEFAULT_DOCUMENT_SEPARATOR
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
        passages = []
        for source in result["sources"]:
            page = source.metadata.get("page")
            label = f"Page {page + 1}" if isinstance(page, int) else "Resume"
            evidence.append(f"{label}: {source.page_content}")
            start = source.metadata["start_index"]
            passages.append(
                {
                    "id": source.id,
                    "source": source.metadata["source"],
                    "page": page + 1 if isinstance(page, int) else None,
                    "start": start,
                    "end": start + len(source.page_content),
                }
            )
    except Exception as error:
        span.set_outputs({"answer": None, "evidence": [], "error": str(error)})
        mlflow.update_current_trace(response_preview=f"**Execution failed**\n\n{error}")
        raise
    context = DEFAULT_DOCUMENT_SEPARATOR.join(
        source.page_content for source in result["sources"]
    )
    output = {
        "answer": answer,
        "evidence": evidence,
        "passages": passages,
        "context": context,
        "context_chars": len(context),
    }
    span.set_outputs(output)
    sources = (
        "\n\n".join(
            f"`{passage['id'][:12]}` {text}"
            for passage, text in zip(passages, evidence, strict=True)
        )
        or "No passages retrieved."
    )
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
    sweep_id: str | None = None,
    review_cases: tuple[str, ...] = (),
) -> str:
    """Predict fresh answers even when a dataset contains earlier saved outputs."""
    from app.modules.rag_pipeline import ChatRAGPipeline
    from evaluation.config import execution_configuration, execution_identity

    models = [settings.llm.model, settings.embedding.model]
    if model_digests is not None and not all(m in model_digests for m in models):
        raise ValueError(
            "Install the profile's chat and embedding models in Ollama first"
        )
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
    if missing := set(review_cases) - cases.keys():
        raise ValueError(f"Unknown review cases: {sorted(missing)}")

    mlflow.set_experiment(experiment_id=experiment_id)
    client = MlflowClient()
    identity = execution_identity(settings)
    identity["model_digests"] = (
        {m: model_digests[m] for m in models} if model_digests else {}
    )
    with TemporaryDirectory(prefix="chatcv-benchmark-") as temporary:
        isolated = settings.model_copy(deep=True)
        work = Path(temporary)
        (work / "about.txt").touch()
        isolated.data.about_me_path = str(work / "about.txt")
        isolated.data.vector_db_path = str(work / "index")
        pipeline = ChatRAGPipeline(isolated)
        configuration = execution_configuration(isolated)
        # Preserve the model key used by existing answer traces and review exports.
        configuration["chat"] = configuration.pop("llm")

        @mlflow.trace(name="ChatCV answer", span_type="CHAIN")
        def predict_fn(
            case_id: str, question: str, **saved_fields: Any
        ) -> dict[str, Any]:
            if question != cases[case_id]["question"]:
                raise ValueError("Dataset question changed during evaluation")
            span = mlflow.get_current_active_span()
            if span is None:
                raise RuntimeError("MLflow prediction trace is unavailable")
            if case_id in review_cases:
                mlflow.update_current_trace(tags={"chatcv.review_case": case_id})
            return _capture(pipeline, cases[case_id], span, configuration)

        with mlflow.start_run(
            experiment_id=experiment_id, run_name=profile_name
        ) as run:
            run_id = run.info.run_id
            mlflow.set_tags(
                {"chatcv.kind": "benchmark", "chatcv.reference_dataset_id": dataset_id}
            )
            if sweep_id:
                mlflow.set_tag("chatcv.sweep", sweep_id)
            mlflow.log_params(
                {
                    "embedding.chunk_size": settings.embedding.chunk_size,
                    "embedding.chunk_overlap": settings.embedding.chunk_overlap,
                    "vectorstore.retrieval_k": settings.vectorstore.retrieval_k,
                    "embedding.model": settings.embedding.model,
                    "llm.model": settings.llm.model,
                    "llm.temperature": settings.llm.temperature,
                }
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
            index_id = pipeline.vectorstore_manager.index_id
            if index_id:
                mlflow.log_param("index_id", index_id)
            manifest = {
                "index_id": index_id,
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
            latencies, lengths = [], []
            for trace_id in trace_ids:
                trace = client.get_trace(trace_id, display=False)
                if trace.info.execution_duration is not None:
                    latencies.append(trace.info.execution_duration)
                root = next(span for span in trace.data.spans if span.parent_id is None)
                if isinstance(root.outputs, dict) and "context_chars" in root.outputs:
                    lengths.append(root.outputs["context_chars"])
            mlflow.log_metric("benchmark.cases", len(cases))
            mlflow.log_metric(
                "benchmark.mean_latency_ms",
                sum(latencies) / len(latencies) if latencies else 0,
            )
            if lengths:
                mlflow.log_metric(
                    "benchmark.mean_context_chars", sum(lengths) / len(lengths)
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
