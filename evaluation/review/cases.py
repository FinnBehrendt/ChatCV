"""Frozen demo cases and their review identity."""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from evaluation.datasets import content_hash

_CASES = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "live_judge"
    / "demo_resume_v1.json"
)
Split = Literal["calibration", "validation"]


class SyntheticCase(BaseModel):
    case_id: str
    group: str
    split: Split
    kind: str = "generated"
    change: str = "original"
    question: str
    answer: str
    passages: list[str]

    @property
    def inputs(self) -> dict[str, Any]:
        return {"question": self.question}

    @property
    def outputs(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "evidence": [
                {"position": position, "text": text}
                for position, text in enumerate(self.passages, start=1)
            ],
        }


class SyntheticDataset(BaseModel):
    version: str
    cases: list[SyntheticCase]
    # Preserve the question/answer hash and historical datasets without a receipt.
    capture: dict[str, Any] | None = Field(default=None, exclude=True)

    def identity(self, split: Split) -> dict[str, str]:
        selected = [case.model_dump() for case in self.cases if case.split == split]
        identity = {
            "version": self.version,
            "sha256": content_hash(self.model_dump()),
            "split_sha256": content_hash(selected),
        }
        if self.capture is not None:
            identity["capture_sha256"] = content_hash(self.capture)
        return identity


def load_dataset() -> SyntheticDataset:
    """Reconstruct each benchmark retrieval in its original rank order."""
    snapshot = json.loads(_CASES.read_text(encoding="utf-8"))
    passages = snapshot["passages"]
    cases = []
    for row in snapshot["cases"]:
        evidence = [passages[key] for key in row.pop("retrieved")]
        cases.append(SyntheticCase(**row, passages=evidence))
    return SyntheticDataset(version=snapshot["version"], cases=cases)
