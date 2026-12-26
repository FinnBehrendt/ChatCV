"""Load captured ChatCV responses for the fresh blind review."""

import json
import re
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

from evaluation.datasets import content_hash
from evaluation.review.cases import SyntheticCase, SyntheticDataset

HOLDOUT_VERSION = "fresh-questions-v1"
CATALOG = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "live_judge"
    / "fresh_questions_v1.json"
)
NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]


class _Response(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    case_id: NonBlank
    question: NonBlank
    answer: NonBlank
    passages: list[NonBlank] = Field(min_length=1)


def load_holdout(path: Path) -> SyntheticDataset:
    """Check the capture receipt before creating any MLflow resources."""
    data = json.loads(path.read_bytes())
    dataset = validate_holdout(data)
    receipt = json.loads(path.with_name("capture.json").read_bytes())
    if [row["case_id"] for row in data] != [c.case_id for c in dataset.cases]:
        raise ValueError("Expected the original capture order")
    bind_capture(dataset, data, receipt)
    return dataset


def bind_capture(dataset: SyntheticDataset, data: object, receipt: object) -> None:
    from evaluation.config import execution_configuration, load_profile

    if not isinstance(receipt, dict) or set(receipt) != {
        "configuration",
        "responses_sha256",
    }:
        raise ValueError("Invalid capture receipt")
    if receipt["responses_sha256"] != content_hash(data):
        raise ValueError("Responses differ from the capture receipt")

    _, profile = load_profile()
    config = receipt["configuration"]
    if not isinstance(config, dict):
        raise TypeError("Missing capture configuration")
    settings = config.copy()
    models = settings.pop("model_digests", None)
    source = settings.pop("source_sha256", None)
    lock = settings.pop("lockfile_sha256", None)
    if (
        settings != execution_configuration(profile)
        or not isinstance(models, dict)
        or set(models) != {profile.llm.model, profile.embedding.model}
        or not all(
            isinstance(d, str) and re.fullmatch(r"[a-f0-9]{64}", d)
            for d in (source, lock, *models.values())
        )
    ):
        raise ValueError("Invalid demo capture configuration or digests")
    dataset.capture = receipt


def validate_holdout(data: object) -> SyntheticDataset:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    rows = TypeAdapter(list[_Response]).validate_python(data)
    indexed = {row.case_id: row for row in rows}
    if len(rows) != len(indexed) or set(indexed) != {q["case_id"] for q in catalog}:
        raise ValueError("Expected one response per fresh question")
    cases = []
    for item in catalog:
        row = indexed[item["case_id"]]
        if row.question != item["question"]:
            raise ValueError(f"Question mismatch for {row.case_id}")
        cases.append(
            SyntheticCase(
                case_id=row.case_id,
                group=row.case_id,
                split="validation",
                question=row.question,
                answer=row.answer,
                passages=row.passages,
            )
        )
    return SyntheticDataset(version=HOLDOUT_VERSION, cases=cases)
