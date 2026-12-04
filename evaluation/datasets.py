"""Register and verify native MLflow datasets without changing released data."""

import hashlib
import json
from pathlib import Path
from typing import Any

from mlflow.exceptions import MlflowException
from mlflow.genai.datasets import create_dataset, get_dataset
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RESUME = ROOT / "data" / "CV_Demo.pdf"
CASES = Path(__file__).parent / "datasets" / "demo_resume" / "v1" / "cases.json"
JUDGE_CASES = CASES.with_name("judge_cases.yml")


def content_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def resume_text(path: Path = RESUME) -> str:
    return "\n\n".join(
        f"Page {number}: {page.extract_text()}"
        for number, page in enumerate(PdfReader(path).pages, 1)
    )


def reference_hash(records: list[dict[str, Any]]) -> str:
    return content_hash(
        sorted(
            [
                {"inputs": row["inputs"], "expectations": row["expectations"]}
                for row in records
            ],
            key=lambda row: row["inputs"]["case_id"],
        )
    )


def scoring_rows(cases: list[dict[str, Any]], resume: str) -> list[dict[str, Any]]:
    """Keep historical reviewed snapshots compatible with the native SDK route."""
    return [
        {
            "inputs": {
                "case_id": case["case_id"],
                "question": case["question"],
                "expected_facts": {
                    f"F{n}": fact for n, fact in enumerate(case["expected_facts"], 1)
                },
                "retrieved_passages": case["evidence"],
            },
            "outputs": case["answer"],
            "expectations": {
                "question": case["question"],
                "expected_facts": {
                    f"F{n}": fact for n, fact in enumerate(case["expected_facts"], 1)
                },
                "answerability": case["answerability"],
                "expected_gap": case.get("expected_gap") or "",
                "complete_resume": resume,
            },
        }
        for case in cases
    ]


def register_records(
    name: str,
    experiment_id: str,
    records: list[dict[str, Any]],
    tags: dict[str, str],
) -> str:
    """Reuse an identical named release; reject name reuse with changed content."""
    if not records or len({r["inputs"]["case_id"] for r in records}) != len(records):
        raise ValueError("A dataset needs unique case IDs and at least one case")
    try:
        dataset = get_dataset(name=name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        dataset = create_dataset(name=name, experiment_id=experiment_id, tags=tags)
        dataset.merge_records(records)
    expected = {row["inputs"]["case_id"]: row for row in records}
    actual = dataset.to_df().to_dict("records")
    if len(actual) != len(expected) or any(
        (dataset.tags or {}).get(key) != value for key, value in tags.items()
    ):
        raise ValueError("Dataset release differs; choose a new dataset name")
    for row in actual:
        original = expected.get(row["inputs"].get("case_id"))
        if original is None or any(
            row.get(key) != original.get(key, {} if key == "outputs" else None)
            for key in ("inputs", "outputs", "expectations")
        ):
            raise ValueError("Dataset release differs; choose a new dataset name")
        if "source" in original:
            source = row.get("source")
            if (
                getattr(source, "source_data", None)
                != original["source"]["source_data"]
            ):
                raise ValueError("Dataset source differs; choose a new dataset name")
    return dataset.dataset_id


def register_reference_dataset(
    name: str,
    experiment_id: str,
    *,
    cases_path: Path = CASES,
    resume: Path = RESUME,
) -> str:
    cases = json.loads(cases_path.read_text())
    text = resume_text(resume)
    records = [
        {
            "inputs": {"case_id": c["case_id"], "question": c["question"]},
            "expectations": {
                "expected_facts": {
                    f"F{n}": fact for n, fact in enumerate(c["expected_facts"], 1)
                },
                "expected_evidence": c["expected_evidence"],
                "answerability": c["answerability"],
                "expected_gap": c.get("expected_gap") or "",
                "complete_resume": text,
            },
        }
        for c in cases
    ]
    return register_records(
        name,
        experiment_id,
        records,
        {
            "chatcv.dataset_role": "reference",
            "chatcv.records_sha256": reference_hash(records),
            "chatcv.resume_sha256": hashlib.sha256(resume.read_bytes()).hexdigest(),
        },
    )


def register_reviewed_dataset(
    baseline: Path,
    experiment_id: str,
    name: str | None = None,
    *,
    resume: Path = RESUME,
) -> str:
    content = baseline.read_bytes()
    exported = json.loads(content)
    cases = exported["cases"]
    if (
        not exported["review_complete"]
        or not cases
        or any(
            c["validation_errors"] or c["review_status"] != "complete" for c in cases
        )
    ):
        raise ValueError("A complete, validated human review is required")
    resume_sha = hashlib.sha256(resume.read_bytes()).hexdigest()
    if any(c["configuration"]["resume_sha256"] != resume_sha for c in cases):
        raise ValueError("Reviewed corpus differs from the demo PDF")
    sha = hashlib.sha256(content).hexdigest()
    records = [
        {
            **row,
            "source": {
                "source_type": "TRACE",
                "source_data": {"trace_id": case["trace_id"]},
            },
        }
        for row, case in zip(
            scoring_rows(cases, resume_text(resume)), cases, strict=True
        )
    ]
    return register_records(
        name or f"ChatCV reviewed {sha[:16]}",
        experiment_id,
        records,
        {
            "chatcv.dataset_role": "reviewed",
            "chatcv.snapshot_sha256": sha,
            "chatcv.resume_sha256": resume_sha,
        },
    )


def prepare_judge_review(
    baseline: Path,
    experiment_id: str,
    scenarios: Path = JUDGE_CASES,
) -> str:
    """Prepare controlled cases and a fresh review queue without model inference."""
    import mlflow
    import yaml
    from mlflow.entities import MlflowExperimentLocation

    from evaluation.reference_review import create_uniform_review

    exported = json.loads(baseline.read_text())
    if not exported["review_complete"] or any(
        c["validation_errors"] or c["review_status"] != "complete"
        for c in exported["cases"]
    ):
        raise ValueError("Use a complete reviewed source export")
    originals = {c["case_id"]: c for c in exported["cases"]}
    specs = yaml.safe_load(scenarios.read_text())["cases"]
    if not {s["source_case_id"] for s in specs} <= set(originals):
        raise ValueError(
            "The reviewed source is missing cases required by the scenario manifest"
        )
    groups: dict[str, str] = {}
    prepared = []
    for spec in specs:
        split = spec["split"]
        source_id = spec["source_case_id"]
        if split not in {"calibration", "validation"} or (
            source_id in groups and groups[source_id] != split
        ):
            raise ValueError("Keep each original question in one declared split")
        groups[source_id] = split
        original = originals[source_id]
        case = {
            key: original.get(key)
            for key in [
                "question",
                "answerability",
                "expected_facts",
                "expected_evidence",
                "expected_gap",
                "configuration",
            ]
        }
        case.update(
            {
                "case_id": spec["case_id"],
                "split": split,
                "answer": spec.get("answer", original["answer"]),
                "evidence": [
                    p
                    for p in original["evidence"]
                    if not p.startswith(f"Page {spec.get('exclude_page')}: ")
                ],
                "origin": {
                    "case_id": source_id,
                    "trace_id": original["trace_id"],
                    "answer_changed": "answer" in spec,
                    "excluded_evidence_page": spec.get("exclude_page"),
                },
            }
        )
        prepared.append(case)
    if not prepared or len({c["case_id"] for c in prepared}) != len(prepared):
        raise ValueError("Controlled cases need unique nonempty IDs")
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run(
        experiment_id=experiment_id, run_name="Judge calibration cases"
    ) as run:
        run_id = run.info.run_id
        trace_ids = []
        for case in prepared:
            with mlflow.start_span(
                name=case["case_id"],
                trace_destination=MlflowExperimentLocation(experiment_id=experiment_id),
            ) as span:
                span.set_inputs(
                    {k: v for k, v in case.items() if k not in {"answer", "evidence"}}
                )
                span.set_outputs(
                    {"answer": case["answer"], "evidence": case["evidence"]}
                )
                facts = (
                    "\n\n".join(
                        f"F{n}. {f}" for n, f in enumerate(case["expected_facts"], 1)
                    )
                    or "None."
                )
                sources = "\n\n".join(case["evidence"])
                mlflow.update_current_trace(
                    tags={
                        "chatcv.result_kind": (
                            "controlled_variant"
                            if case["origin"]["answer_changed"]
                            or case["origin"]["excluded_evidence_page"] is not None
                            else "unchanged_control"
                        ),
                        "chatcv.reference_case_id": case["case_id"],
                    },
                    request_preview=f"**Question**\n\n{case['question']}\n\n**Expected facts**\n\n{facts}\n\n**Information gap**\n\n{case['expected_gap'] or 'Fully answerable. Select n/a.'}",
                    response_preview=f"**Answer**\n\n{case['answer']}\n\n**Retrieved sources**\n\n{sources}",
                )
                trace_ids.append(span.trace_id)
        mlflow.flush_trace_async_logging()
        queue_name = f"Review judge cases {run_id[:8]}"
        queue_id = create_uniform_review(
            mlflow.MlflowClient(), experiment_id, trace_ids, queue_name=queue_name
        )
        mlflow.set_tags(
            {"chatcv.kind": "judge_cases", "chatcv.review_queue": queue_name}
        )
        mlflow.log_dict(
            {
                "run_id": run_id,
                "experiment_id": experiment_id,
                "case_ids": [c["case_id"] for c in prepared],
                "trace_ids": trace_ids,
                "queue_id": queue_id,
                "queue_name": queue_name,
                "splits": {
                    s: [c["case_id"] for c in prepared if c["split"] == s]
                    for s in ["calibration", "validation"]
                },
            },
            "benchmark.json",
        )
        mlflow.log_dict({"cases": prepared}, "prepared_cases.json")
        mlflow.log_dict(exported, "reference/source_review.json")
        mlflow.log_param(
            "source_review_sha256", hashlib.sha256(baseline.read_bytes()).hexdigest()
        )
    return run_id
