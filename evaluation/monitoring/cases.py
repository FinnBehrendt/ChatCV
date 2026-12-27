"""Portable live case schema, independent of tracker access."""

from typing import Any, Literal

from pydantic import BaseModel, Field, StrictInt, model_validator

FeedbackStatus = Literal["pending", "missing", "error", "invalid", "valid"]
AssessmentKind = Literal["judge_feedback", "human_feedback", "human_expectation"]


class Passage(BaseModel):
    position: StrictInt
    text: str
    source: str | None = None


class Judgment(BaseModel):
    status: FeedbackStatus
    value: Any = None
    rationale: str | None = None
    evidence_positions: list[int] = Field(default_factory=list)
    unresolved_evidence_positions: list[int] = Field(default_factory=list)
    error_code: str | None = None


class OriginalAssessment(Judgment):
    name: str
    kind: AssessmentKind
    assessment_id: str | None
    overrides: str | None
    active: bool
    updated_at_ms: int | None
    scorer_name: str | None
    scorer_version: str | None
    scorer_mode: Literal["experimental", "regular"] | None = None


class CaseVersion(BaseModel):
    chat_model: str | None
    embedding_model: str | None
    rag_config_fingerprint: str | None
    judge_input_schema: str
    judge_fingerprint: str
    judge_model: str
    judge_model_digest: str
    judge_rubric_version: str
    judge_definition_run_id: str
    judge_mode: Literal["experimental", "regular"] = "experimental"


class LiveCase(BaseModel):
    schema_version: Literal[1]
    request_id: str
    trace_id: str
    started_at_ms: int
    duration_ms: int | None
    company: str | None
    question: str
    answer: str
    passages: list[Passage]
    versions: CaseVersion
    original_judge: dict[str, Judgment]
    original_assessments: dict[str, list[OriginalAssessment]]

    @model_validator(mode="after")
    def check_passage_positions(self) -> "LiveCase":
        positions = [passage.position for passage in self.passages]
        if any(position < 1 for position in positions) or positions != sorted(
            set(positions)
        ):
            raise ValueError("Passage positions must be positive and increasing")
        return self


class TraceLosses(BaseModel):
    queue_dropped: int | None = None
    export_failed: int | None = None
    discarded_at_shutdown: int | None = None
