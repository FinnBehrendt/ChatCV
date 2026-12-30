import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, call, patch
from uuid import uuid4

import pytest
from mlflow.entities import (
    AssessmentSource,
    Expectation,
    Feedback,
    Span,
    Trace,
    TraceData,
    TraceInfo,
    TraceLocation,
    TraceState,
)
from mlflow.store.entities import PagedList
from mlflow.tracing.constant import AssessmentMetadataKey
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)

from app.monitoring.chat import ChatContent, ChatReport, ChatVersions, Evidence
from app.monitoring.mlflow import (
    EVIDENCE_SOURCES_ATTRIBUTE,
    JUDGE_INPUT_TAG,
    LIVE_EXPERIMENT,
    _trace_payload,
)
from evaluation import live_cases
from evaluation.datasets import content_hash
from evaluation.judges.live import CRITERIA, LiveJudgeDefinition

NOW = datetime(2026, 12, 8, 12, tzinfo=UTC)
DEFINITION = LiveJudgeDefinition("synthetic:latest", "a" * 64)
SOURCE = "http://127.0.0.1:5002"
GATEWAY = "http://127.0.0.1:5003"
RUN_ID = "definition-run"
EXPERIMENT = "test-live-experiment"


def _manifest():
    return {
        **DEFINITION.manifest(),
        "fingerprint": DEFINITION.fingerprint,
        "gateway_endpoint": "source",
        "selection": {"start_ms": 1, "end_ms": int(NOW.timestamp() * 1000) + 1},
        "scorer_versions": {
            DEFINITION.scorer_name(criterion): 2 for criterion in CRITERIA
        },
    }


def _trace(*, reason="selected", age=600, legacy=False, assessments=(), lost=False):
    selected = reason == "selected"
    started = NOW - timedelta(seconds=age, milliseconds=20)
    request_id = str(uuid4())
    outcome = "error" if reason == "ineligible_outcome" else "completed"
    report = ChatReport(
        request_id,
        started,
        20,
        outcome,
        selected,
        reason,
        ChatVersions("synthetic-chat", "synthetic-embed", "config-v1"),
        "Example GmbH",
        (
            ChatContent(
                "Womit arbeitet Ada?",
                "Ada nutzt Python. Zum Standort gibt es keine Angaben.",
                (Evidence(1, "Ada nutzt Python.\n", "cv"), Evidence(3, "", None)),
            )
            if selected
            else None
        ),
    )
    request = ExportTraceServiceRequest.FromString(_trace_payload(report))
    wire_span = request.resource_spans[0].scope_spans[0].spans[0]
    tags = {}
    for attribute in list(wire_span.attributes):
        if legacy and attribute.key in {
            EVIDENCE_SOURCES_ATTRIBUTE,
            f"mlflow.traceTag.{JUDGE_INPUT_TAG}",
        }:
            wire_span.attributes.remove(attribute)
        elif attribute.key.startswith("mlflow.traceTag."):
            tags[attribute.key.removeprefix("mlflow.traceTag.")] = (
                attribute.value.string_value
            )
        elif legacy and attribute.key == "mlflow.spanOutputs":
            passage = attribute.value.kvlist_value.values[1].value.array_value.values[0]
            passage.kvlist_value.values.add(key="source").value.string_value = "cv"
    span = Span.from_otel_proto(wire_span, location_id=EXPERIMENT)
    return (
        Trace(
            TraceInfo(
                trace_id=span.trace_id,
                trace_location=TraceLocation.from_experiment_id(EXPERIMENT),
                request_time=int(started.timestamp() * 1000),
                state=TraceState.OK,
                execution_duration=20,
                tags=tags,
                assessments=list(assessments),
            ),
            TraceData([] if lost else [span]),
        ),
        request_id,
    )


def _feedback(
    index, *, value=None, rationale=None, error=None, version="2", valid=True
):
    return Feedback(
        name=DEFINITION.scorer_name(CRITERIA[index]),
        value=value,
        rationale=rationale,
        error=error,
        valid=valid,
        metadata={AssessmentMetadataKey.SCORER_VERSION: version},
    )


def _fake_tracker(tmp_path, monkeypatch, pages):
    manifest = tmp_path / "live_judge_definition.json"
    manifest.write_text(json.dumps(_manifest()), encoding="utf-8")
    client = Mock()
    client.get_experiment_by_name.return_value.experiment_id = EXPERIMENT
    client.get_run.return_value.info.experiment_id = EXPERIMENT
    client.get_run.return_value.info.status = "FINISHED"
    client.get_run.return_value.data.tags = {
        "chatcv.kind": "experimental-live-judge",
        "chatcv.evidence_sha256": content_hash(_manifest()),
    }
    client.download_artifacts.return_value = str(manifest)
    client.search_traces.side_effect = pages
    constructor = Mock(return_value=client)
    monkeypatch.setattr(live_cases, "MlflowClient", constructor)
    return client, constructor


def _records(path: Path):
    return {
        case["request_id"]: case
        for line in (path / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if (case := json.loads(line))
    }


def _metrics(path: Path):
    return json.loads((path / "metrics.json").read_text(encoding="utf-8"))


def test_exports_current_trace_format_and_replays_when_the_source_is_offline(
    tmp_path, monkeypatch
):
    support = _feedback(
        0, value="unsupported", rationale="Widerspruch zu [P1], [P1] und [P9]."
    )
    human = Feedback(
        name="source_support",
        value="supported",
        rationale="Durch [P1] belegt.",
        source=AssessmentSource(source_type="HUMAN", source_id="private-reviewer"),
    )
    newer = _feedback(
        0, value="supported", rationale="Andere Scorer-Version.", version="3"
    )
    overridden = _feedback(
        0, value="no_factual_claims", rationale="Obsolete", valid=False
    )
    first, first_id = _trace(
        assessments=[
            support,
            human,
            Expectation(name="source_support", value="supported"),
            newer,
            overridden,
            _feedback(1, value="relevant", rationale="Direkt."),
            _feedback(2, value="not_applicable", rationale="Kein Verzicht."),
        ]
    )
    old, _ = _trace(
        legacy=True,
        assessments=[
            _feedback(0, value="no_factual_claims", rationale="Nur Verzicht."),
            _feedback(1, error=RuntimeError("private diagnostic")),
            _feedback(2, value="unjustified", rationale=" [P3] "),
        ],
    )
    recent, recent_id = _trace(
        age=599,
        assessments=[
            _feedback(1, value="bogus", rationale="Invalid category"),
        ],
    )
    lost, _ = _trace(lost=True)
    sampled_out, _ = _trace(reason="sampled_out")
    follow_up, _ = _trace(reason="follow_up")
    project, _ = _trace(reason="project_context")
    summary, _ = _trace(reason="summary")
    failed, _ = _trace(reason="ineligible_outcome")
    client, constructor = _fake_tracker(
        tmp_path,
        monkeypatch,
        [
            PagedList([first, old, recent, lost], token="page-2"),
            PagedList(
                [sampled_out, follow_up, project, summary, failed, first], token=None
            ),
        ],
    )
    export = tmp_path / "export"
    live_cases.export_live_cases(
        SOURCE,
        RUN_ID,
        export,
        as_of=NOW,
        losses=live_cases.TraceLosses(queue_dropped=2),
    )
    client.get_experiment_by_name.assert_called_once_with(LIVE_EXPERIMENT)
    assert client.search_traces.call_args_list == [
        call(experiment_ids=[EXPERIMENT], max_results=100, page_token=None),
        call(experiment_ids=[EXPERIMENT], max_results=100, page_token="page-2"),
    ]
    original = _records(export)
    assert set(original) == {first_id, recent_id}
    assert original[first_id]["passages"] == [
        {"position": 1, "text": "Ada nutzt Python.\n", "source": "cv"},
        {"position": 3, "text": "", "source": None},
    ]
    assert original[first_id]["versions"] == {
        "chat_model": "synthetic-chat",
        "embedding_model": "synthetic-embed",
        "rag_config_fingerprint": "config-v1",
        "judge_input_schema": "numbered-passages-v1",
        "judge_fingerprint": DEFINITION.fingerprint,
        "judge_model": DEFINITION.model,
        "judge_model_digest": DEFINITION.model_digest,
        "judge_rubric_version": "live-rag-v1",
        "judge_definition_run_id": RUN_ID,
        "judge_mode": "experimental",
    }
    original_support = original[first_id]["original_judge"]["source_support"]
    assert original_support == {
        "status": "valid",
        "value": "unsupported",
        "rationale": "Widerspruch zu [P1], [P1] und [P9].",
        "error_code": None,
        "evidence_positions": [1],
        "unresolved_evidence_positions": [9],
    }
    history = original[first_id]["original_assessments"]["source_support"]
    assert [item["kind"] for item in history] == [
        "judge_feedback",
        "human_feedback",
        "human_expectation",
        "judge_feedback",
        "judge_feedback",
    ]
    assert history[1]["value"] == "supported"
    assert history[1]["evidence_positions"] == [1]
    assert history[3]["scorer_version"] == "3"
    assert history[4]["active"] is False
    saved = (export / "cases.jsonl").read_text(encoding="utf-8")
    assert "private-reviewer" not in saved and "private diagnostic" not in saved
    assert original[recent_id]["original_judge"]["relevance"]["status"] == "invalid"
    assert original[recent_id]["original_judge"]["abstention"]["status"] == "pending"

    report = _metrics(export)
    assert report["feedback_grace_seconds"] == 600
    assert report["population"] == {
        "observed_traces": 9,
        "observed_eligible": 5,
        "observed_selected": 4,
        "exported_cases": 2,
        "total_requests": None,
        "total_eligible": None,
        "total_selected": None,
        "outcomes": {"completed": 8, "error": 1},
        "selection_reasons": {
            "selected": 4,
            "sampled_out": 1,
            "follow_up": 1,
            "project_context": 1,
            "summary": 1,
            "ineligible_outcome": 1,
        },
        "selection_rate": {
            "numerator": 4,
            "denominator": 5,
            "scope": "observed_eligible",
            "rate": 0.8,
        },
    }
    assert report["trace_losses"] == {
        "observed_selected_without_exportable_case": 2,
        "app_log_counts": {
            "queue_dropped": 2,
            "export_failed": None,
            "discarded_at_shutdown": None,
        },
    }
    criteria = report["criteria"]
    assert criteria["source_support"]["coverage"] == {
        "numerator": 2,
        "denominator": 4,
        "scope": "observed_selected",
        "rate": 0.5,
    }
    assert criteria["source_support"]["categories"]["no_factual_claims"] == 1
    assert (
        criteria["source_support"]["quality_distribution"]["unsupported"]["rate"] == 1
    )
    assert "no_factual_claims" not in criteria["source_support"]["quality_distribution"]
    assert criteria["abstention"]["categories"]["not_applicable"] == 1
    assert (
        criteria["abstention"]["quality_distribution"]["unjustified"]["denominator"]
        == 1
    )
    assert criteria["relevance"]["statuses"] == {
        "pending": 0,
        "missing": 1,
        "error": 1,
        "invalid": 1,
        "valid": 1,
    }

    client.reset_mock()
    constructor.reset_mock(side_effect=True)
    constructor.side_effect = RuntimeError("The source tracker is offline")
    alternate = LiveJudgeDefinition("synthetic-v2:latest", "b" * 64)
    gateway = Mock(return_value=alternate)
    monkeypatch.setattr(live_cases, "verified_definition", gateway)
    mock_tracking_uri = Mock()
    monkeypatch.setattr(live_cases.mlflow, "set_tracking_uri", mock_tracking_uri)
    monkeypatch.setattr(live_cases.mlflow.tracing, "disable", Mock())
    scorers = [
        Mock(return_value=Feedback(value="supported", rationale="Belegt durch [P1].")),
        Mock(side_effect=ConnectionError("private diagnostic")),
        Mock(return_value=Feedback(value="justified", rationale="Standort fehlt.")),
    ]
    build = Mock(return_value=scorers)
    monkeypatch.setattr(LiveJudgeDefinition, "scorers", build)
    replay = tmp_path / "replay"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "live_cases",
            "replay",
            "--cases",
            str(export / "cases.jsonl"),
            "--output",
            str(replay),
            "--gateway-uri",
            GATEWAY,
            "--gateway-endpoint",
            "replay-gateway",
            "--model",
            alternate.model,
        ],
    )
    with patch.dict("os.environ"):
        live_cases.main()

    constructor.assert_not_called()
    assert not client.mock_calls
    assert gateway.call_args_list == [
        call(GATEWAY, "replay-gateway", alternate.model)
    ] * (1 + 2 * len(CRITERIA) * len(original))
    mock_tracking_uri.assert_called_once_with(GATEWAY)
    live_cases.mlflow.tracing.disable.assert_called_once()
    build.assert_called_once_with("gateway:/replay-gateway")
    expected = call(
        inputs={"question": "Womit arbeitet Ada?"},
        outputs={
            "answer": "Ada nutzt Python. Zum Standort gibt es keine Angaben.",
            "evidence": [
                {"position": 1, "text": "Ada nutzt Python.\n"},
                {"position": 3, "text": ""},
            ],
        },
    )
    for scorer in scorers:
        assert scorer.call_args_list == [expected] * 2

    assert (export / "cases.jsonl").read_text(encoding="utf-8") == saved
    replayed = _records(replay)
    assert set(replayed) == set(original)
    for case_id, record in replayed.items():
        assert {key: record[key] for key in original[case_id]} == original[case_id]
        assert record["replay_judge_fingerprint"] == alternate.fingerprint
        assert record["replay_judge"]["source_support"]["evidence_positions"] == [1]
        assert record["replay_judge"]["relevance"]["status"] == "error"
    assert _metrics(replay)["criteria"]["relevance"]["statuses"]["error"] == 2


@pytest.mark.parametrize("when, expected_calls", [("before", 1), ("after", 2)])
def test_replay_discards_bundle_on_transient_gateway_change(
    tmp_path, monkeypatch, when, expected_calls
):
    from argparse import Namespace

    trace, _ = _trace()
    _fake_tracker(tmp_path, monkeypatch, [PagedList([trace], token=None)])
    export = tmp_path / "export"
    live_cases.export_live_cases(SOURCE, RUN_ID, export, as_of=NOW)
    replay = tmp_path / "replay"
    args = Namespace(
        cases=export / "cases.jsonl",
        output=replay,
        gateway_uri=GATEWAY,
        gateway_endpoint="replay",
        model=DEFINITION.model,
    )
    changed = LiveJudgeDefinition(DEFINITION.model, "c" * 64)
    # First scorer succeeds. The model changes just before or during a failing second call.
    checks = [DEFINITION] * (3 if when == "before" else 4) + [changed, DEFINITION]
    monkeypatch.setattr(live_cases, "verified_definition", Mock(side_effect=checks))
    monkeypatch.setattr(live_cases.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(live_cases.mlflow.tracing, "disable", Mock())
    scorer = Mock(
        side_effect=[Feedback(value="supported", rationale="OK"), ConnectionError()]
    )
    monkeypatch.setattr(LiveJudgeDefinition, "scorers", Mock(return_value=[scorer] * 3))

    with pytest.raises(ValueError, match="Gateway model changed"):
        live_cases._replay(args)

    assert scorer.call_count == expected_calls
    assert not replay.exists()


def test_empty_export_and_replay_omit_rates_and_require_no_gateway(
    tmp_path, monkeypatch
):
    _, constructor = _fake_tracker(tmp_path, monkeypatch, [PagedList([], token=None)])
    export = tmp_path / "export"
    live_cases.export_live_cases(SOURCE, RUN_ID, export, as_of=NOW)
    constructor.reset_mock()

    gateway = Mock(
        side_effect=AssertionError("Empty replay must not contact a gateway")
    )
    monkeypatch.setattr(live_cases, "verified_definition", gateway)
    replay = tmp_path / "replay"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "live_cases",
            "replay",
            "--cases",
            str(export / "cases.jsonl"),
            "--output",
            str(replay),
            "--gateway-uri",
            GATEWAY,
            "--gateway-endpoint",
            "unused",
        ],
    )
    with patch.dict("os.environ"):
        live_cases.main()
    gateway.assert_not_called()
    constructor.assert_not_called()
    assert _records(export) == _records(replay) == {}
    for directory in (export, replay):
        metrics = _metrics(directory)
        for criterion in metrics["criteria"].values():
            assert criterion["coverage"]["denominator"] == 0
            assert "rate" not in criterion["coverage"]
            assert all(
                "rate" not in ratio
                for ratio in criterion["quality_distribution"].values()
            )
    assert "rate" not in _metrics(export)["population"]["selection_rate"]


def test_replay_rejects_an_unsupported_export_version(tmp_path, monkeypatch):
    trace, request_id = _trace()
    _fake_tracker(tmp_path, monkeypatch, [PagedList([trace], token=None)])
    export = tmp_path / "export"
    live_cases.export_live_cases(SOURCE, RUN_ID, export, as_of=NOW)
    record = _records(export)[request_id]
    record["schema_version"] = 2
    source = tmp_path / "future.jsonl"
    source.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid live case on line 1"):
        live_cases.load_cases(source)


@pytest.mark.parametrize("schema", [None, "unknown-schema"])
def test_replay_requires_current_judge_input_schema(tmp_path, monkeypatch, schema):
    trace, request_id = _trace()
    _fake_tracker(tmp_path, monkeypatch, [PagedList([trace], token=None)])
    export = tmp_path / "export"
    live_cases.export_live_cases(SOURCE, RUN_ID, export, as_of=NOW)
    record = _records(export)[request_id]
    record["versions"]["judge_input_schema"] = schema
    source = tmp_path / "incompatible.jsonl"
    source.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid live case on line 1"):
        live_cases.load_cases(source)


def test_regular_export_uses_approved_window_and_separate_results(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    definition = replace(DEFINITION, mode="regular")
    criterion = CRITERIA[0]
    regular_feedback = Feedback(
        name=definition.scorer_name(criterion),
        value="supported",
        rationale="Regular [P1].",
        metadata={AssessmentMetadataKey.SCORER_VERSION: "1"},
    )
    experimental_feedback = _feedback(0, value="unsupported", rationale="Experimental.")
    during, request_id = _trace(assessments=(experimental_feedback, regular_feedback))
    before, _ = _trace(age=601, assessments=(regular_feedback,))
    after, _ = _trace(age=400, assessments=(regular_feedback,))
    manifest = {
        **definition.manifest(),
        "fingerprint": definition.fingerprint,
        "gateway_endpoint": "source",
        "scorer_versions": {definition.scorer_name(c): 1 for c in CRITERIA},
        "selection": {
            "approval_run_id": "a" * 32,
            "validation_run_id": "b" * 32,
            "report_sha256": "c" * 64,
            "dataset": {"version": "live-synthetic-v1"},
            "start_ms": during.info.request_time,
            "end_ms": after.info.request_time,
        },
    }
    client, _ = _fake_tracker(
        tmp_path, monkeypatch, [PagedList([before, during, after], None)]
    )
    (tmp_path / "live_judge_definition.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    client.get_run.return_value.data.tags = {
        "chatcv.kind": "regular-live-judge",
        "chatcv.evidence_sha256": content_hash(manifest),
    }
    output = tmp_path / "regular"
    live_cases.export_live_cases(SOURCE, RUN_ID, output, as_of=NOW)
    records = _records(output)
    assert list(records) == [request_id]
    assert records[request_id]["versions"]["judge_mode"] == "regular"
    assert (
        records[request_id]["original_judge"]["source_support"]["value"] == "supported"
    )
    history = records[request_id]["original_assessments"]["source_support"]
    assert {item["scorer_mode"] for item in history} == {"regular", "experimental"}
    metrics = _metrics(output)
    assert metrics["judge_definition"]["selection"]["approval_run_id"] == "a" * 32
    assert metrics["population"]["observed_selected"] == 1


@pytest.mark.parametrize("change", ["window", "version", "missing_hash"])
def test_experimental_export_checks_the_complete_manifest(
    tmp_path, monkeypatch, change
):
    client, _ = _fake_tracker(tmp_path, monkeypatch, [])
    manifest = _manifest()
    if change == "window":
        manifest["selection"]["start_ms"] += 1
    elif change == "version":
        manifest["scorer_versions"][DEFINITION.scorer_name(CRITERIA[0])] = 999
    else:
        del client.get_run.return_value.data.tags["chatcv.evidence_sha256"]
    (tmp_path / "live_judge_definition.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="evidence hash"):
        live_cases.export_live_cases(SOURCE, RUN_ID, tmp_path / "export", as_of=NOW)
    client.search_traces.assert_not_called()
    assert not (tmp_path / "export").exists()


def test_experimental_export_excludes_later_regular_population(tmp_path, monkeypatch):
    during, request_id = _trace(age=600)
    later, _ = _trace(age=300)
    client, _ = _fake_tracker(tmp_path, monkeypatch, [PagedList([during, later], None)])
    manifest = _manifest()
    manifest["selection"] = {
        "start_ms": during.info.request_time,
        "end_ms": later.info.request_time,
    }
    (tmp_path / "live_judge_definition.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    client.get_run.return_value.data.tags["chatcv.evidence_sha256"] = content_hash(
        manifest
    )
    live_cases.export_live_cases(SOURCE, RUN_ID, tmp_path / "export", as_of=NOW)
    assert list(_records(tmp_path / "export")) == [request_id]
    assert _metrics(tmp_path / "export")["population"]["observed_selected"] == 1
