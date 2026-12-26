import json
from pathlib import Path

import pytest

from evaluation.config import execution_identity, load_profile
from evaluation.datasets import content_hash
from evaluation.live_review import load_dataset
from evaluation.review.holdout import CATALOG, load_holdout, validate_holdout


@pytest.fixture
def responses() -> list[dict[str, object]]:
    questions = json.loads(CATALOG.read_text(encoding="utf-8"))
    assert len(questions) == 10
    assert all(set(item) == {"case_id", "question"} for item in questions)
    previous = {case.question for case in load_dataset().cases}
    fresh = {item["question"] for item in questions}
    assert len(fresh) == 10 and fresh.isdisjoint(previous)
    return [
        dict(item, answer="Example", passages=["Second", "First"]) for item in questions
    ]


def test_fresh_validation_order(responses: list[dict[str, object]]) -> None:
    dataset = validate_holdout(responses[::-1])
    assert [case.case_id for case in dataset.cases] == [r["case_id"] for r in responses]
    assert all(case.split == "validation" for case in dataset.cases)
    assert all(case.passages == ["Second", "First"] for case in dataset.cases)


@pytest.mark.parametrize(
    "change",
    [
        {"case_id": "fresh-02"},
        {"case_id": "cv-analytics-employer-18"},
        {"question": "Different question"},
        {"answer": "  "},
        {"answer": 123},
        {"passages": []},
        {"passages": ["text", "\n"]},
        {"passages": [123]},
        {"expected": "supported"},
    ],
)
def test_invalid_capture(
    tmp_path: Path, responses: list[dict[str, object]], change: dict[str, object]
) -> None:
    responses[0].update(change)
    path = tmp_path / "responses.json"
    path.write_text(json.dumps(responses), encoding="utf-8")
    with pytest.raises(ValueError):
        load_holdout(path)


@pytest.mark.parametrize(
    "change", ["missing", "responses", "model", "digest", "source", "settings", "order"]
)
def test_holdout_requires_matching_capture(tmp_path, responses, change):
    _, profile = load_profile()
    config = execution_identity(profile)
    config["model_digests"] = {
        profile.llm.model: "a" * 64,
        profile.embedding.model: "b" * 64,
    }
    receipt = {"configuration": config, "responses_sha256": content_hash(responses)}
    if change == "order":
        responses.reverse()
        receipt["responses_sha256"] = content_hash(responses)
    if change == "responses":
        responses[0]["answer"] = "Edited answer"
    if change == "model":
        del config["model_digests"][profile.llm.model]
    if change == "digest":
        config["model_digests"][profile.embedding.model] = "unknown"
    if change == "source":
        del config["source_sha256"]
    if change == "settings":
        config["vectorstore"]["retrieval_k"] += 1
    if change != "missing":
        (tmp_path / "capture.json").write_text(json.dumps(receipt))
    path = tmp_path / "responses.json"
    path.write_text(json.dumps(responses))
    with pytest.raises((FileNotFoundError, ValueError)):
        load_holdout(path)
