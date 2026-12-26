"""Score saved ChatCV benchmark outputs with a pinned, previously reviewed judge."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.entities import TraceState
from mlflow.genai.datasets import get_dataset
from mlflow.genai.scorers import Scorer, get_scorer

from evaluation.benchmarking.compare_reference_judges import (
    bind_local_judge,
    compare_case,
    evaluate_saved_cases,
    has_contract_issue,
    publish_verdicts,
)
from evaluation.datasets import reference_hash, resume_text, scoring_rows
from evaluation.judges.facts import FACT_SCHEMA, LEGACY_SCHEMA, registry_name
from evaluation.reports import write_report
from evaluation.traces import root_span

POSITIVE_LABELS = {
    "retrieval_by_fact": "found",
    "answer_by_fact": "correct",
    "unsupported_claims": "none",
    "information_gaps": "appropriate",
}


def _benchmark_cases(
    client: MlflowClient, run_id: str, work: Path
) -> tuple[str, str, list[dict[str, Any]], list[dict[str, Any]]]:
    run = client.get_run(run_id)
    if run.info.status != "FINISHED" or run.data.tags.get("chatcv.kind") != "benchmark":
        raise ValueError("Select a finished ChatCV benchmark run")
    manifest = json.loads(
        Path(client.download_artifacts(run_id, "benchmark.json", str(work))).read_text()
    )
    dataset_id = manifest["reference_dataset_id"]
    trace_ids = manifest["trace_ids"]
    if (
        manifest["run_id"] != run_id
        or manifest["experiment_id"] != run.info.experiment_id
        or dataset_id != run.data.tags.get("chatcv.reference_dataset_id")
        or len(trace_ids) != len(set(trace_ids))
    ):
        raise ValueError("Benchmark manifest does not match the saved run")

    corpus = client.list_artifacts(run_id, "corpus")
    if len(corpus) != 1 or corpus[0].is_dir:
        raise ValueError(
            "Restore the benchmark's single corpus artifact before scoring"
        )
    resume = Path(client.download_artifacts(run_id, corpus[0].path, str(work)))
    corpus_sha = hashlib.sha256(resume.read_bytes()).hexdigest()
    reference_text = resume_text(resume)
    dataset = get_dataset(dataset_id=dataset_id)
    rows = dataset.to_df().to_dict("records")
    tags = dataset.tags or {}
    if (
        tags.get("chatcv.records_sha256") != reference_hash(rows)
        or tags.get("chatcv.resume_sha256") != corpus_sha
        or manifest["configuration"]["resume_sha256"] != corpus_sha
    ):
        raise ValueError(
            "Benchmark reference or corpus changed; restore the original release"
        )
    by_id = {row["inputs"]["case_id"]: row for row in rows}
    if (
        not by_id
        or len(by_id) != len(rows)
        or sorted(by_id) != sorted(manifest["case_ids"])
        or len(trace_ids) != len(by_id)
    ):
        raise ValueError("Benchmark reference membership does not match the saved run")

    cases = []
    failed = []
    seen = set()
    for trace_id in trace_ids:
        trace = client.get_trace(trace_id, display=False)
        root = root_span(trace)
        inputs = root.inputs
        case_id = inputs.get("case_id")
        if (
            case_id not in by_id
            or case_id in seen
            or trace.info.experiment_id != run.info.experiment_id
            or trace.info.request_metadata.get("mlflow.sourceRun") != run_id
        ):
            raise ValueError("Benchmark trace membership does not match the saved run")
        seen.add(case_id)
        row = by_id[case_id]
        expected = row["expectations"]
        facts = {
            f"F{number}": fact
            for number, fact in enumerate(inputs["expected_facts"], 1)
        }
        if (
            inputs["question"] != row["inputs"]["question"]
            or facts != expected["expected_facts"]
            or inputs["answerability"] != expected["answerability"]
            or (inputs.get("expected_gap") or "") != expected["expected_gap"]
            or inputs["expected_evidence"] != expected["expected_evidence"]
            or expected["complete_resume"] != reference_text
            or inputs["configuration"]["resume_sha256"] != corpus_sha
        ):
            raise ValueError(f"Benchmark trace references differ for {case_id}")
        outputs = root.outputs if isinstance(root.outputs, dict) else {}
        answer = outputs.get("answer")
        evidence = outputs.get("evidence")
        if (
            trace.info.state != TraceState.OK
            or outputs.get("error")
            or not isinstance(answer, str)
            or not answer.strip()
            or not isinstance(evidence, list)
            or any(not isinstance(passage, str) for passage in evidence)
        ):
            failed.append({"case_id": case_id, "trace_id": trace_id})
            continue
        cases.append(
            {**inputs, "trace_id": trace_id, "answer": answer, "evidence": evidence}
        )
    return dataset_id, reference_text, cases, failed


def _quality_summary(
    evaluations: list[dict[str, Any]], cases: list[dict[str, Any]]
) -> dict[str, dict[str, int | float]]:
    summary = {}
    for dimension, positive in POSITIVE_LABELS.items():
        labels = [
            label
            for case, evaluation in zip(cases, evaluations, strict=True)
            if dimension != "information_gaps" or case["answerability"] != "full"
            for label in evaluation["comparisons"][dimension].values()
        ]
        valid = [label for label in labels if label["status"] == "scored"]
        counts: dict[str, int | float] = {
            "applicable": len(labels),
            "valid": len(valid),
            "invalid_or_missing": len(labels) - len(valid),
            "positive": sum(label["judge"] == positive for label in valid),
        }
        if labels:
            counts["coverage"] = len(valid) / len(labels)
        if valid:
            counts["rate"] = counts["positive"] / len(valid)
        summary[dimension] = counts
    return summary


def score_benchmark(
    benchmark_id: str,
    judge_run_id: str,
    destination: Path,
    *,
    experiment_id: str,
    installed_models: dict[str, str],
    ollama_port: int = 11434,
) -> str:
    """Reuse the exact model and scorer versions recorded by a human comparison."""
    judge = load_judge(judge_run_id, installed_models, ollama_port)
    return score_with_judge(
        benchmark_id, judge, destination, experiment_id=experiment_id
    )


@dataclass(frozen=True)
class ValidatedJudge:
    run_id: str
    model_uri: str
    digest: str
    endpoint: str
    schema_version: str
    evidence: dict[str, float]
    versions: dict[str, int]
    names: dict[str, str]
    scorers: list[Scorer]


def load_judge(
    judge_run_id: str, installed_models: dict[str, str], ollama_port: int
) -> ValidatedJudge:
    """Resolve all pinned judge artifacts before generating benchmark answers."""
    client = MlflowClient()
    validation = client.get_run(judge_run_id)
    evidence = {
        key: value
        for key, value in validation.data.metrics.items()
        if key.startswith("human_agreement.") or key == "judge_contract.issue_cases"
    }
    if (
        validation.info.status != "FINISHED"
        or validation.data.tags.get("chatcv.kind") != "judge"
        or validation.data.tags.get("chatcv.split") != "validation"
        or not any(key.startswith("human_agreement.") for key in evidence)
    ):
        raise ValueError(
            "Select a finished ChatCV judge validation run with human agreement"
        )
    params = validation.data.params
    schema_version = validation.data.tags.get("chatcv.judge_schema", LEGACY_SCHEMA)
    if schema_version not in {FACT_SCHEMA, LEGACY_SCHEMA}:
        raise ValueError("Unknown judge schema version in validation run")
    model_uri = params["model"]
    model, digest = model_uri.removeprefix("ollama:/"), params["model_digest"]
    if (
        not model_uri.startswith("ollama:/")
        or not digest
        or installed_models.get(model) != digest
    ):
        raise ValueError("Install the exact Ollama model digest recorded by validation")
    endpoint = f"http://127.0.0.1:{ollama_port}/v1/chat/completions"

    with TemporaryDirectory(prefix="chatcv-score-") as temporary:
        prompts = json.loads(
            Path(
                client.download_artifacts(judge_run_id, "judge_prompts.json", temporary)
            ).read_text()
        )
        versions = json.loads(
            Path(
                client.download_artifacts(
                    judge_run_id, "registered_judges.json", temporary
                )
            ).read_text()
        )
    scorers: list[Scorer] = []
    names = {}
    for role in ("retrieval_judge", "answer_judge"):
        candidates = [name for name in versions if name.startswith(f"chatcv_{role}_")]
        if len(candidates) != 1 or type(versions[candidates[0]]) is not int:
            raise ValueError(
                f"Validation does not pin one registered version for {role}"
            )
        name = candidates[0]
        registered = get_scorer(
            name=name,
            version=versions[name],
            experiment_id=validation.info.experiment_id,
        )
        inference = getattr(registered, "inference_params", None)
        if not isinstance(inference, dict) or name != registry_name(
            role,
            prompts[role],
            model_uri,
            digest,
            params["ollama_endpoint"],
            inference,
            schema_version,
        ):
            raise ValueError("Registered judge settings differ from the validation run")
        scorers.append(
            bind_local_judge(
                registered,
                role=role,
                schema_version=schema_version,
                instructions=prompts[role],
                model=model_uri,
                inference_params=inference,
                endpoint=endpoint,
            )
        )
        names[role] = name

    return ValidatedJudge(
        run_id=judge_run_id,
        model_uri=model_uri,
        digest=digest,
        endpoint=endpoint,
        schema_version=schema_version,
        evidence=evidence,
        versions=versions,
        names=names,
        scorers=scorers,
    )


def score_with_judge(
    benchmark_id: str, judge: ValidatedJudge, destination: Path, *, experiment_id: str
) -> str:
    if destination.exists():
        raise ValueError("Choose an unused judge report path")
    client = MlflowClient()
    with TemporaryDirectory(prefix="chatcv-score-") as temporary:
        dataset_id, reference_text, cases, failed = _benchmark_cases(
            client, benchmark_id, Path(temporary)
        )
    model = judge.model_uri.removeprefix("ollama:/")
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run(
        experiment_id=experiment_id, run_name=f"{model} | score {benchmark_id[:8]}"
    ) as run:
        run_id = run.info.run_id
        benchmark = client.get_run(benchmark_id).data
        if sweep_id := benchmark.tags.get("chatcv.sweep"):
            mlflow.set_tag("chatcv.sweep", sweep_id)
            mlflow.log_params(benchmark.params)
            mlflow.log_metrics(
                {
                    key: value
                    for key, value in benchmark.metrics.items()
                    if key.startswith("benchmark.")
                }
            )
        mlflow.set_tags(
            {
                "chatcv.kind": "benchmark_score",
                "chatcv.source_run_id": benchmark_id,
                "chatcv.reference_dataset_id": dataset_id,
                "chatcv.judge_validation_run_id": judge.run_id,
                "chatcv.judge_schema": judge.schema_version,
            }
        )
        mlflow.log_params(
            {
                "model": judge.model_uri,
                "model_digest": judge.digest,
                "ollama_endpoint": judge.endpoint,
            }
        )
        rows = scoring_rows(cases, reference_text)
        evaluations = evaluate_saved_cases(rows, judge.scorers) if rows else {}
        verdicts = [
            compare_case(case, evaluations.get(case["case_id"], {}), judge.names)
            for case in cases
        ]
        summary = _quality_summary(verdicts, cases)
        publish_verdicts(cases, verdicts, run_id, judge.model_uri, with_human=False)
        report = {
            "run_id": run_id,
            "benchmark_run_id": benchmark_id,
            "reference_dataset_id": dataset_id,
            "judge_validation_run_id": judge.run_id,
            "validation_metrics": judge.evidence,
            "model": judge.model_uri,
            "model_digest": judge.digest,
            "registered_judges": judge.versions,
            "schema_version": judge.schema_version,
            "summary": summary,
            "cases": verdicts,
            "failed_generation": failed,
        }
        mlflow.log_dict(report, "benchmark_scores.json")
        mlflow.log_metrics(
            {
                f"judge_quality.{dimension}.{metric}": value
                for dimension, counts in summary.items()
                for metric, value in counts.items()
            }
        )
        mlflow.log_metrics(
            {
                "judge_quality.cases_total": len(cases) + len(failed),
                "judge_quality.cases_eligible": len(cases),
                "judge_quality.failed_generation": len(failed),
                "judge_contract.issue_cases": sum(
                    has_contract_issue(case) for case in verdicts
                ),
            }
        )
    write_report(destination, report)
    return run_id
