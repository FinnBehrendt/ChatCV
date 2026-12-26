"""Regular scoring owns inference and drains late trace exports without server jobs."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from mlflow.entities import Feedback

from evaluation import live_regular
from evaluation.judges.live import LiveJudgeDefinition
from tests.test_live_cases import _trace


def test_short_window_scores_late_trace_without_online_jobs(monkeypatch):
    trace, _ = _trace()
    start = trace.info.request_time
    clock = [0.0]
    monkeypatch.setattr(live_regular, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        live_regular, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    monkeypatch.setattr(
        live_regular, "time_ns", lambda: (start + int(clock[0] * 1000)) * 1_000_000
    )
    client = Mock()
    client.search_traces.side_effect = lambda **_: type(
        "Page", (list,), {"token": None}
    )([trace] if clock[0] >= 5 else [])
    judge = Mock(
        return_value=Feedback(name="regular_test", value="supported", rationale="[P1]")
    )
    judge.name = "regular_test"
    judge.scorer_version = 1
    definition = LiveJudgeDefinition("fixture", "a" * 64, mode="regular")
    verify = Mock(return_value=definition)
    logged = Mock()
    monkeypatch.setattr(live_regular.mlflow, "log_feedback", logged)
    end = live_regular.score_window(
        client, "experiment", [judge], definition, verify, start, 1, drain_seconds=10
    )
    assert end == start + 1000
    judge.assert_called_once()
    assert clock[0] >= 10
    logged.assert_called_once()
    assert logged.call_args.kwargs["metadata"]["mlflow.assessment.scorerVersion"] == "1"
    client.upsert_online_scoring_config.assert_not_called()


def test_model_change_during_inference_never_publishes_feedback(monkeypatch):
    trace, _ = _trace()
    definition = LiveJudgeDefinition("fixture", "a" * 64, mode="regular")
    current = [definition]

    def infer(**_):
        current[0] = replace(definition, model_digest="b" * 64)
        return Feedback(name="test", value="supported", rationale="[P1]")

    judge = Mock(side_effect=infer)
    logged = Mock()
    monkeypatch.setattr(live_regular.mlflow, "log_feedback", logged)
    with pytest.raises(ValueError, match="changed"):
        live_regular.score_trace(trace, [judge], definition, lambda: current[0])
    logged.assert_not_called()
