from typing import get_args
from unittest.mock import Mock, call

import mlflow
import pytest
from mlflow.entities import Feedback
from mlflow.genai.scorers import Scorer

from evaluation import live_pilot
from evaluation.live_judge import (
    CRITERIA,
    DEFAULT_MODEL,
    TRACE_FILTER,
    LiveJudgeDefinition,
    feedback_status,
)

DEFINITION = LiveJudgeDefinition(DEFAULT_MODEL, "a" * 64)


def test_native_judge_definitions_survive_mlflow_serialization():
    manifest = DEFINITION.manifest()
    assert manifest["mode"] == "experimental"
    assert manifest["model_digest"] == "a" * 64
    assert (
        DEFINITION.fingerprint
        != LiveJudgeDefinition(DEFAULT_MODEL, "b" * 64).fingerprint
    )
    assert (
        DEFINITION.fingerprint
        != LiveJudgeDefinition("another:latest", "a" * 64).fingerprint
    )

    for criterion, scorer in zip(
        CRITERIA, DEFINITION.scorers("gateway:/pilot"), strict=True
    ):
        restored = Scorer.model_validate(scorer.model_dump())
        assert restored.name == DEFINITION.scorer_name(criterion)
        assert restored.model == "gateway:/pilot"
        assert (
            restored.instructions == manifest["criteria"][criterion.key]["instructions"]
        )
        assert restored.template_variables == {"inputs", "outputs"}
        assert get_args(restored.feedback_value_type) == criterion.labels


@pytest.mark.parametrize(
    ("feedback", "status"),
    [
        (None, "missing"),
        (Feedback(name="source_support", error=RuntimeError("judge offline")), "error"),
        (
            Feedback(name="source_support", value="nonsense", rationale="Text"),
            "invalid",
        ),
        (
            Feedback(name="source_support", value="unsupported", rationale=" "),
            "invalid",
        ),
        (
            Feedback(
                name="source_support",
                value="unsupported",
                rationale="No supporting evidence.",
            ),
            "valid",
        ),
        (
            Feedback(
                name="source_support",
                value="no_factual_claims",
                rationale="Only a refusal.",
            ),
            "valid",
        ),
    ],
)
def test_feedback_status_does_not_conflate_judge_error_and_quality(feedback, status):
    assert feedback_status(CRITERIA[0], feedback) == status


def test_pilot_starts_filtered_scorers_and_stops_them_on_exit(monkeypatch, tmp_path):
    monkeypatch.setattr(live_pilot, "gettempdir", lambda: str(tmp_path))
    tracking_uri = "http://127.0.0.1:5002"
    original_uri = mlflow.get_tracking_uri()
    client = Mock()
    client.get_experiment_by_name.return_value.experiment_id = "live-id"
    client.get_experiment_by_name.return_value.lifecycle_stage = "active"
    client.create_run.return_value.info.run_id = "definition-id"
    scorers = [Mock(scorer_version=i + 1) for i in range(len(CRITERIA))]
    for scorer, criterion in zip(scorers, CRITERIA, strict=True):
        scorer.name = DEFINITION.scorer_name(criterion)
    store = Mock()
    store.list_scorers.return_value = []
    store.upsert_online_scoring_config.side_effect = [
        scorers[0],
        RuntimeError("tracker unavailable"),
        None,
        None,
    ]
    monkeypatch.setattr(live_pilot, "verified_definition", lambda *_: DEFINITION)
    monkeypatch.setattr(live_pilot, "MlflowClient", Mock(return_value=client))
    monkeypatch.setattr(live_pilot, "MlflowTrackingStore", Mock(return_value=store))
    monkeypatch.setattr(LiveJudgeDefinition, "scorers", Mock(return_value=scorers))

    with (
        pytest.raises(RuntimeError, match="tracker unavailable"),
        live_pilot.experimental_scoring(tracking_uri, "pilot"),
    ):
        pytest.fail("A failed activation must never yield a pilot")

    assert mlflow.get_tracking_uri() == original_uri
    tags = client.log_dict.call_args.args[1]
    assert tags["fingerprint"] == DEFINITION.fingerprint
    assert tags["scorer_versions"] == {s.name: i for i, s in enumerate(scorers, 1)}
    client.set_terminated.assert_called_once_with("definition-id")
    assert store.upsert_online_scoring_config.call_args_list == [
        call(
            scorer=scorer,
            experiment_id="live-id",
            sample_rate=1.0,
            filter_string=TRACE_FILTER,
        )
        for scorer in scorers[:2]
    ] + [
        call(scorer=scorer, experiment_id="live-id", sample_rate=0.0)
        for scorer in scorers[:2]
    ]


@pytest.mark.parametrize(
    "uri",
    [
        "https://127.0.0.1:5002",
        "http://example.test:5002",
        "http://user:pass@localhost:5002",
        "http://localhost:5002/path",
        "http://localhost:5002?query=yes",
    ],
)
def test_pilot_requires_local_http_services(uri):
    with pytest.raises(ValueError, match="loopback"):
        live_pilot.local_url(uri)
