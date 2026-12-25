"""Load captured ChatCV responses for the fresh blind review."""

import json
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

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
    """Match a JSON array of responses to the catalog, preserving retrieval order."""
    return validate_holdout(json.loads(path.read_bytes()))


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
