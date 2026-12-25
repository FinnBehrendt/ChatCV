import json
from pathlib import Path

import pytest

from evaluation.live_review import load_dataset
from evaluation.review.holdout import CATALOG, load_holdout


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


def test_fresh_validation_order(
    tmp_path: Path, responses: list[dict[str, object]]
) -> None:
    path = tmp_path / "responses.json"
    path.write_text(json.dumps(responses[::-1]), encoding="utf-8")
    dataset = load_holdout(path)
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
