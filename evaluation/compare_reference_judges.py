"""Compare local MLflow judges with a completed ChatCV review export."""

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import mlflow
from mlflow.entities import AssessmentError, AssessmentSource, AssessmentSourceType
from mlflow.exceptions import MlflowException
from mlflow.genai.datasets import get_dataset
from mlflow.genai.datasets.evaluation_dataset import EvaluationDataset
from mlflow.genai.scorers import Scorer, get_scorer

from evaluation.datasets import (
    RESUME,
    content_hash,
    register_reviewed_dataset,
    resume_text,
    scoring_rows,
)
from evaluation.judge_schema import (
    FACT_PROMPTS,
    FACT_SCHEMA,
    registry_name,
    structured_judge,
)
from evaluation.reference_review import FACT_LABELS
from evaluation.reports import write_report

INFERENCE_PARAMS = {"temperature": 0, "max_tokens": 1200, "reasoning_effort": "low"}


def compare_case(
    case: dict[str, Any],
    row: dict[str, Any],
    scorer_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    human = case.get("normalized_review")
    fact_ids = [f"F{number}" for number in range(1, len(case["expected_facts"]) + 1)]
    verdicts = {}
    raw_verdicts = {}
    rationale = {}
    errors = {}
    for judge in ("retrieval_judge", "answer_judge"):
        column = (scorer_names or {}).get(judge, judge)
        value = row.get(f"{column}/value")
        raw_verdicts[judge] = (
            None if isinstance(value, float) and not math.isfinite(value) else value
        )
        if isinstance(value, dict):
            verdicts[judge] = [f"{key}={label}" for key, label in value.items()]
        else:
            verdicts[judge] = value if isinstance(value, list) else []
        explanation = row.get(f"{column}/rationale")
        if isinstance(explanation, str):
            rationale[judge] = explanation
        error = row.get(f"{column}/error_message")
        if isinstance(error, str):
            errors[judge] = error

    comparisons = {}
    unexpected_fields = {}
    duplicate_fields = {}
    invalid_entries = {}
    for judge, dimensions in (
        ("retrieval_judge", ["retrieval_by_fact"]),
        ("answer_judge", ["answer_by_fact", "unsupported_claims", "information_gaps"]),
    ):
        remaining: dict[str, str | None] = {}
        duplicates = []
        malformed = []
        for entry in verdicts[judge]:
            if not isinstance(entry, str) or "=" not in entry:
                malformed.append(entry)
                continue
            field, label = entry.split("=", 1)
            field = field.strip().casefold()
            if re.fullmatch(r"f[1-9]\d*", field):
                field = field.upper()
            if field in remaining:
                remaining[field] = None
                duplicates.append(field)
            else:
                remaining[field] = label.strip().casefold()
        if duplicates:
            duplicate_fields[judge] = sorted(set(duplicates))
        if malformed:
            invalid_entries[judge] = malformed
        for dimension in dimensions:
            if dimension in FACT_LABELS:
                prefix = dimension.removesuffix("_by_fact")
                labels = {
                    field: human[dimension][field] if human is not None else None
                    for field in fact_ids
                }
                allowed = FACT_LABELS[dimension]
            else:
                labels = {dimension: human[dimension] if human is not None else None}
                allowed = (
                    {"none", "present"}
                    if dimension == "unsupported_claims"
                    else (
                        {"n/a"}
                        if case["answerability"] == "full"
                        else {"appropriate", "inappropriate"}
                    )
                )
            comparisons[dimension] = {
                (
                    f"{prefix}_{key.lower()}" if dimension in FACT_LABELS else key
                ): _compare_label(human_label, remaining.pop(key, None), allowed)
                for key, human_label in labels.items()
            }
        if remaining:
            unexpected_fields[judge] = remaining
    return {
        "case_id": case["case_id"],
        "trace_id": case["trace_id"],
        "comparisons": comparisons,
        "rationale": rationale,
        "errors": errors,
        "unexpected_fields": unexpected_fields,
        "duplicate_fields": duplicate_fields,
        "invalid_entries": invalid_entries,
        "raw_judge_values": raw_verdicts,
    }


def _compare_label(human: str | None, judge: Any, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(judge, str) or judge not in allowed:
        status = "invalid_or_missing"
    elif human is not None:
        status = "matches" if judge == human else "disagreements"
    else:
        status = "scored"
    return {
        **({"human": human} if human is not None else {}),
        "judge": judge,
        "status": status,
    }


def has_contract_issue(case: dict[str, Any]) -> bool:
    return any(
        case[key]
        for key in (
            "errors",
            "unexpected_fields",
            "duplicate_fields",
            "invalid_entries",
        )
    ) or any(
        label["status"] == "invalid_or_missing"
        for labels in case["comparisons"].values()
        for label in labels.values()
    )


def _summarize(cases: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    summary = {}
    for dimension in (*FACT_LABELS, "unsupported_claims", "information_gaps"):
        labels = [
            label
            for case in cases
            for label in case["comparisons"][dimension].values()
            if label["human"] != "n/a"
        ]
        counts = {
            status: sum(label["status"] == status for label in labels)
            for status in ("matches", "disagreements", "invalid_or_missing")
        }
        summary[dimension] = {
            "applicable": len(labels),
            "valid": counts["matches"] + counts["disagreements"],
            **counts,
        }
    return summary


def publish_verdicts(
    cases: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    run_id: str,
    model: str,
    *,
    with_human: bool = True,
) -> None:
    """Publish human-readable native tables and scalar feedback after inference."""
    client = mlflow.MlflowClient()
    rows = []
    attached = 0
    for original, comparison in zip(cases, comparisons, strict=True):
        try:
            trace = client.get_trace(original["trace_id"], display=False)
        except MlflowException as error:
            if error.error_code not in {
                "RESOURCE_DOES_NOT_EXIST",
                "INVALID_PARAMETER_VALUE",
            }:
                raise
            trace = None
        if trace is not None:
            root = next(s for s in trace.data.spans if s.parent_id is None)
            if (
                root.inputs.get("question") != original["question"]
                or not isinstance(root.outputs, dict)
                or root.outputs.get("answer") != original["answer"]
                or root.outputs.get("evidence", []) != original["evidence"]
            ):
                raise ValueError("Source trace differs from the reviewed answer")
            attached += 1
        for dimension, labels in comparison["comparisons"].items():
            role = (
                "retrieval_judge"
                if dimension == "retrieval_by_fact"
                else "answer_judge"
            )
            for field, label in labels.items():
                name = (
                    "unsupported_claims_detected"
                    if field == "unsupported_claims"
                    else field
                )
                rationale = comparison["rationale"].get(role)
                rows.append(
                    {
                        "case_id": original["case_id"],
                        "question": original["question"],
                        "answer": original["answer"],
                        "sources": "\n\n".join(original["evidence"]),
                        "field": name,
                        **label,
                        "rationale": rationale,
                        "source_trace_id": original["trace_id"],
                    }
                )
                if trace is not None:
                    invalid = label["status"] == "invalid_or_missing"
                    mlflow.log_feedback(
                        trace_id=trace.trace_id,
                        name=name,
                        value=None if invalid else label["judge"],
                        error=(
                            AssessmentError(
                                "INVALID_JUDGE_RESPONSE",
                                comparison["errors"].get(role)
                                or "Missing or invalid judge label",
                            )
                            if invalid
                            else None
                        ),
                        rationale=rationale,
                        source=AssessmentSource(
                            source_type=AssessmentSourceType.LLM_JUDGE,
                            source_id=f"{model}@{run_id}",
                        ),
                        metadata={
                            "chatcv.judge_run_id": run_id,
                            **(
                                {"chatcv.frozen_human_label": label["human"]}
                                if with_human
                                else {}
                            ),
                        },
                    )
                    if not with_human:
                        continue
                    mlflow.log_feedback(
                        trace_id=trace.trace_id,
                        name=f"agreement.{name}",
                        value=label["status"] == "matches",
                        source=AssessmentSource(
                            source_type=AssessmentSourceType.CODE, source_id=run_id
                        ),
                        metadata={
                            "chatcv.judge_run_id": run_id,
                            "chatcv.human": label["human"],
                            "chatcv.judge": label["judge"],
                        },
                    )
    if rows:
        mlflow.log_table(
            {key: [row[key] for row in rows] for key in rows[0]},
            "human_judge_comparison.json" if with_human else "judge_scores.json",
        )
    mlflow.log_metric("comparison.source_traces_annotated", attached)


def bind_local_judge(
    registered: Scorer,
    *,
    role: str,
    schema_version: str,
    instructions: str,
    model: str,
    inference_params: dict[str, Any],
    endpoint: str,
) -> Scorer:
    value_type = dict[str, str] if schema_version == FACT_SCHEMA else list[str]
    if (
        getattr(registered, "instructions", None) != instructions
        or getattr(registered, "model", None) != model
        or getattr(registered, "feedback_value_type", None) != value_type
        or getattr(registered, "inference_params", None) != inference_params
    ):
        raise ValueError("Registered judge differs from the selected definition")
    if schema_version == FACT_SCHEMA:
        return structured_judge(
            registered.name,
            role=role,
            instructions=instructions,
            model=model,
            inference_params=inference_params,
            endpoint=endpoint,
        )
    # MLflow 3.17 does not serialize the local runtime endpoint.
    return mlflow.genai.make_judge(
        name=registered.name,
        instructions=instructions,
        model=model,
        feedback_value_type=list[str],
        inference_params=inference_params,
        base_url=endpoint,
    )


def evaluate_saved_cases(
    data: list[dict[str, Any]] | EvaluationDataset, scorers: list[Scorer]
) -> dict[str, dict[str, Any]]:
    result = mlflow.genai.evaluate(data=data, scorers=scorers)
    if result.result_df is None:
        return {}
    return {
        row["request"]["case_id"]: row for row in result.result_df.to_dict("records")
    }


def compare_reference_judges(
    baseline: Path,
    destination: Path,
    *,
    models: dict[str, str],
    experiment_id: str,
    ollama_port: int = 11434,
    dataset_id: str | None = None,
    resume: Path = RESUME,
) -> None:
    """Run the same rubric over saved cases, then compare with human labels."""
    if baseline.resolve() == destination.resolve():
        raise ValueError("The judge report needs a separate path from the human export")
    if not models or not 1 <= ollama_port <= 65535:
        raise ValueError("Provide a local model and a valid Ollama port")
    content = baseline.read_bytes()
    exported = json.loads(content)
    cases = exported["cases"]
    if (
        not exported["review_complete"]
        or not cases
        or len({case["case_id"] for case in cases}) != len(cases)
        or any(
            case["validation_errors"] or case["review_status"] != "complete"
            for case in cases
        )
    ):
        raise ValueError("A validated and complete human review export is required")
    resume_sha = hashlib.sha256(resume.read_bytes()).hexdigest()
    if any(case["configuration"]["resume_sha256"] != resume_sha for case in cases):
        raise ValueError("The baseline resume does not match the local demo PDF")
    rows = scoring_rows(cases, resume_text(resume))
    baseline_sha = hashlib.sha256(content).hexdigest()
    if dataset_id is None:
        dataset_id = register_reviewed_dataset(baseline, experiment_id, resume=resume)
    dataset = get_dataset(dataset_id=dataset_id)
    if (dataset.tags or {}).get("chatcv.snapshot_sha256") != baseline_sha:
        raise ValueError("The dataset snapshot does not match the human export")
    expected_rows = {row["inputs"]["case_id"]: row for row in rows}
    actual_rows = {}
    original_cases = {case["case_id"]: case for case in cases}
    for row in dataset.to_df().to_dict("records"):
        case_id = row["inputs"].get("case_id")
        if case_id in actual_rows:
            raise ValueError("The dataset contains duplicate case IDs")
        actual_rows[case_id] = {
            key: row[key] for key in ("inputs", "outputs", "expectations")
        }
        original = original_cases.get(case_id)
        source = row.get("source")
        source_data = getattr(source, "source_data", None) or {}
        if original is None or source_data.get("trace_id") != original["trace_id"]:
            raise ValueError("The dataset source does not match the saved trace")
    if actual_rows != expected_rows:
        raise ValueError("The dataset content does not match the human export")
    if destination.exists():
        raise ValueError("Choose an unused judge report path")
    endpoint = f"http://127.0.0.1:{ollama_port}/v1/chat/completions"
    prompts = FACT_PROMPTS
    report: dict[str, Any] = {
        "baseline_sha256": baseline_sha,
        "dataset_id": dataset_id,
        "mlflow_version": mlflow.__version__,
        "experiment_id": experiment_id,
        "endpoint": endpoint,
        "inference_params": INFERENCE_PARAMS,
        "prompts": prompts,
        "schema_version": FACT_SCHEMA,
        "judges": [],
    }
    for model, digest in models.items():
        model_uri = f"ollama:/{model}"
        scorers: list[Scorer] = []
        scorer_names = {}
        registered_versions = {}
        for name, prompt in prompts.items():
            registered_name = registry_name(
                name,
                prompt,
                model_uri,
                digest,
                endpoint,
                INFERENCE_PARAMS,
                FACT_SCHEMA,
            )
            try:
                registered = get_scorer(
                    name=registered_name, experiment_id=experiment_id
                )
            except MlflowException as error:
                if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                    raise
                mlflow.genai.make_judge(
                    name=name,
                    instructions=prompt,
                    model=model_uri,
                    base_url=endpoint,
                    feedback_value_type=dict[str, str],
                    inference_params=INFERENCE_PARAMS,
                ).register(name=registered_name, experiment_id=experiment_id)
                registered = get_scorer(
                    name=registered_name, experiment_id=experiment_id
                )
            scorers.append(
                bind_local_judge(
                    registered,
                    role=name,
                    schema_version=FACT_SCHEMA,
                    instructions=prompt,
                    model=model_uri,
                    inference_params=INFERENCE_PARAMS,
                    endpoint=endpoint,
                )
            )
            scorer_names[name] = registered_name
            registered_versions[registered_name] = registered.scorer_version
        prompt_version = content_hash(prompts)[:12]
        split = exported.get("split", "review")
        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=f"{model} | {split} | {prompt_version}",
        ) as run:
            mlflow.set_tags(
                {
                    "chatcv.kind": "judge",
                    "chatcv.split": split,
                    "chatcv.prompt_version": prompt_version,
                    "chatcv.judge_schema": FACT_SCHEMA,
                    "chatcv.source_run_id": exported.get("benchmark_run_id")
                    or "legacy-export",
                }
            )
            mlflow.log_params(
                {
                    "model": model_uri,
                    "model_digest": digest,
                    "ollama_endpoint": endpoint,
                    "human_baseline_sha256": baseline_sha,
                    **INFERENCE_PARAMS,
                }
            )
            mlflow.log_dict(prompts, "judge_prompts.json")
            mlflow.log_dict(registered_versions, "registered_judges.json")
            evaluations = evaluate_saved_cases(dataset, scorers)
            comparisons = [
                compare_case(case, evaluations.get(case["case_id"], {}), scorer_names)
                for case in cases
            ]
            summary = _summarize(comparisons)
            publish_verdicts(cases, comparisons, run.info.run_id, model_uri)
            mlflow.log_dict(exported, "reference/human_review.json")
            mlflow.log_dict(
                {"model": model_uri, "summary": summary, "cases": comparisons},
                "chatcv_human_comparison.json",
            )
            mlflow.log_metrics(
                {
                    f"human_agreement.{dimension}.{key}": value
                    for dimension, counts in summary.items()
                    for key, value in counts.items()
                }
            )
            mlflow.log_metrics(
                {
                    f"human_agreement.{dimension}.{key}": counts[field]
                    / counts["applicable"]
                    for dimension, counts in summary.items()
                    if counts["applicable"]
                    for key, field in [("rate", "matches"), ("coverage", "valid")]
                }
            )
            mlflow.log_metric(
                "judge_contract.issue_cases",
                sum(has_contract_issue(case) for case in comparisons),
            )
            report["judges"].append(
                {
                    "model": model_uri,
                    "model_digest": digest,
                    "run_id": run.info.run_id,
                    "summary": summary,
                    "cases": comparisons,
                }
            )
    write_report(destination, report)
