"""Blind review and manual activation with isolated MLflow and simulated ratings."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from time import time_ns
from unittest.mock import Mock, patch

import mlflow
import pytest
from mlflow import MlflowClient
from mlflow.entities import AssessmentSource, AssessmentSourceType, Feedback
from mlflow.entities.gateway_endpoint import (
    GatewayEndpointModelConfig,
    GatewayModelLinkageType,
)
from mlflow.genai.label_schemas import list_label_schemas
from mlflow.genai.review_queues import (
    get_review_queue,
    list_review_queue_items,
    set_review_queue_item_status,
)
from mlflow.genai.scorers.registry import MlflowTrackingStore
from mlflow.tracking._tracking_service.utils import _get_store

from app.monitoring.mlflow import LIVE_EXPERIMENT
from evaluation import live_pilot, live_regular, live_review
from evaluation.config import execution_identity, load_profile
from evaluation.datasets import CASES, content_hash
from evaluation.judges.live import CRITERIA, LiveJudgeDefinition
from evaluation.live_pilot import DEFINITION_ARTIFACT
from evaluation.monitoring.evidence import (
    evidence_run,
    log_evidence,
    read_dict,
    tracking_uri,
)
from evaluation.review.holdout import CATALOG
from evaluation.traces import root_span

DEFINITION = LiveJudgeDefinition("fixture-judge:1", "a" * 64)
ENDPOINT = "fixture-endpoint"
REVIEWER = "test-fixture"


@pytest.fixture
def tracker(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live_pilot, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    uri = f"sqlite:///{tmp_path / 'fixture.db'}"
    with tracking_uri(uri):
        client = MlflowClient(tracking_uri=uri)
        experiment_id = client.create_experiment(LIVE_EXPERIMENT)
        backend = _get_store(uri)
        connection = backend.create_gateway_secret(
            "fixture-connection", {"api_key": "fixture-placeholder"}, provider="ollama"
        )
        model = backend.create_gateway_model_definition(
            "fixture-model", connection.secret_id, "ollama", DEFINITION.model
        )
        backend.create_gateway_endpoint(
            ENDPOINT,
            [
                GatewayEndpointModelConfig(
                    model.model_definition_id, GatewayModelLinkageType.PRIMARY
                )
            ],
            usage_tracking=False,
        )
        yield client, uri, experiment_id


@pytest.fixture
def synthetic_judge(monkeypatch):
    judge_class = type(DEFINITION.scorers(f"gateway:/{ENDPOINT}")[0])
    calls = []

    def fixture_score(self, *, inputs, outputs):
        assert set(inputs) == {"question"}
        assert set(outputs) == {"answer", "evidence"}
        calls.append(self.name)
        criterion = next(c for c in CRITERIA if f"_{c.key}_" in self.name)
        return Feedback(
            name=self.name, value=criterion.labels[-1], rationale="Fixture [P1]."
        )

    monkeypatch.setattr(judge_class, "__call__", fixture_score)
    monkeypatch.setattr(live_review, "verified_definition", lambda *_: DEFINITION)
    return calls


def _fill_reviews(queue_id):
    for item in list_review_queue_items(queue_id):
        for criterion in CRITERIA:
            mlflow.log_feedback(
                trace_id=item.item_id,
                name=criterion.key,
                value=criterion.labels[0],
                source=AssessmentSource(
                    source_type=AssessmentSourceType.HUMAN, source_id=REVIEWER
                ),
                rationale="Simulated review fixture.",
            )
        set_review_queue_item_status(
            queue_id, item_id=item.item_id, status="complete", completed_by=REVIEWER
        )


def test_demo_review_matches_saved_benchmark_and_keeps_topics_together():
    dataset = live_review.load_dataset()
    demo = {row["case_id"]: row for row in json.loads(CASES.read_text())}
    assert dataset.version == "live-demo-resume-v1"
    assert len(dataset.cases) == len(demo) == 20
    groups = defaultdict(set)
    counts = defaultdict(Counter)
    rows = []
    for case in sorted(dataset.cases, key=lambda item: item.case_id):
        source = demo[case.case_id]
        assert case.question == source["question"]
        groups[case.group].add(case.split)
        counts[case.split][source["answerability"]] += 1
        rows.append(
            {
                "case_id": case.case_id,
                "question": case.question,
                "answer": case.answer,
                "evidence": case.passages,
            }
        )
    assert all(len(splits) == 1 for splits in groups.values())
    for split in ("calibration", "validation"):
        assert counts[split] == {"full": 6, "partial": 2, "none": 2}
    # Hash of the original benchmark projection, including ordered passage text.
    assert content_hash(rows) == (
        "550c3002d8026ab056d8fa55a77ef5d64c36a2c1e0d43afb8460dc8b4df03205"
    )


def test_synthetic_dataset_counts_and_grouped_holdout():
    fixture = CASES.parents[2] / "live_judge" / "v1" / "cases.json"
    dataset = live_review.SyntheticDataset.model_validate_json(fixture.read_text())
    assert len({case.case_id for case in dataset.cases}) == 20
    assert Counter(case.kind for case in dataset.cases) == {
        "correct": 5,
        "partially_unsupported": 3,
        "unsupported": 3,
        "irrelevant": 3,
        "justified_abstention": 2,
        "unjustified_abstention": 2,
        "partial_answer": 2,
    }
    assert Counter(case.split for case in dataset.cases) == {
        "calibration": 10,
        "validation": 10,
    }
    splits = defaultdict(set)
    for case in dataset.cases:
        assert case.change
        splits[case.question].add(case.split)
    assert all(len(group_splits) == 1 for group_splits in splits.values())


@pytest.mark.parametrize("legacy", [False, True])
def test_blind_validation_manual_approval_and_exact_regular_activation(
    tracker, synthetic_judge, monkeypatch, tmp_path, legacy
):
    client, uri, experiment_id = tracker
    store = MlflowTrackingStore(uri)
    holdout = tmp_path / "fresh.json"
    holdout.write_text(
        json.dumps(
            [
                {**row, "answer": "Example", "passages": ["Saved evidence"]}
                for row in json.loads(CATALOG.read_text())
            ]
        )
    )
    _, profile = load_profile()
    config = execution_identity(profile)
    config["model_digests"] = {
        profile.llm.model: "a" * 64,
        profile.embedding.model: "b" * 64,
    }
    receipt = {
        "configuration": config,
        "responses_sha256": content_hash(json.loads(holdout.read_text())),
    }
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps(receipt))
    review_run, queue_id = live_review.create_blind_review(
        client, "validation", holdout=holdout
    )
    holdout.unlink()
    capture.unlink()
    stored = read_dict(client, review_run, "blind_review.json")
    assert stored["capture"] == receipt
    assert stored["dataset"]["capture_sha256"] == content_hash(receipt)
    if legacy:
        # Archived fresh-review snapshots without receipts are no longer supported.
        del stored["capture"]
        del stored["dataset"]["capture_sha256"]
        log_evidence(client, review_run, "blind_review.json", stored)
    review_experiment = client.get_run(review_run).info.experiment_id
    items = list_review_queue_items(queue_id)
    assert len(items) == 10
    assert not store.list_scorers(review_experiment)
    schemas = get_review_queue(queue_id).schema_ids
    assert {
        schema.name
        for schema in list_label_schemas(review_experiment)
        if schema.schema_id in schemas
    } == {criterion.key for criterion in CRITERIA}
    for item in items:
        trace = client.get_trace(item.item_id, display=False)
        root = root_span(trace)
        assert trace.info.experiment_id != experiment_id
        assert set(root.inputs) == {"question"}
        assert set(root.outputs) == {"answer", "evidence"}
        assert all(
            set(passage) == {"position", "text"} for passage in root.outputs["evidence"]
        )
        assert not trace.info.assessments
    if legacy:
        with pytest.raises(ValueError, match="verified capture receipt"):
            live_review.evaluate_review(
                client, uri, review_run, ENDPOINT, DEFINITION.model
            )
        assert not synthetic_judge
        return
    with pytest.raises(ValueError, match="Complete each blind review"):
        live_review.evaluate_review(client, uri, review_run, ENDPOINT, DEFINITION.model)
    assert not synthetic_judge

    _fill_reviews(queue_id)
    validation_id, digest, report = live_review.evaluate_review(
        client, uri, review_run, ENDPOINT, DEFINITION.model
    )
    assert len(synthetic_judge) == 30
    assert report["case_count"] == 10
    assert report["judge"]["model_digest"] == DEFINITION.model_digest
    assert report["judge"]["scorer_versions"] == {
        name: 1 for name in set(synthetic_judge)
    }
    assert all(name.startswith("regular_") for name in synthetic_judge)
    for counts in report["criteria"].values():
        assert counts["paired_coverage"]["rate"] == 1
        assert counts["agreement"]["rate"] == 0
        assert len(counts["disagreements"]) == 10
    for item in items:
        assessments = client.get_trace(item.item_id, display=False).info.assessments
        assert all(
            a.source.source_type == AssessmentSourceType.HUMAN for a in assessments
        )

    regular_store = Mock(wraps=store)
    monkeypatch.setattr(live_regular, "MlflowTrackingStore", lambda _: regular_store)
    monkeypatch.setattr(live_regular, "verified_definition", lambda *_: DEFINITION)
    monkeypatch.setattr(live_regular, "local_url", Mock())
    with pytest.raises(ValueError, match="manual-approval"):
        live_regular.activate_regular(uri, validation_id, 1)
    regular_store.upsert_online_scoring_config.assert_not_called()
    with pytest.raises(ValueError, match="report and hash"):
        live_review.approve_review(client, uri, validation_id, "0" * 64, REVIEWER)
    approval_id = live_review.approve_review(
        client, uri, validation_id, digest, REVIEWER
    )
    approval = live_review.load_approval(client, approval_id)
    assert approval["validation_run_id"] == validation_id
    assert approval["dataset"] == report["dataset"] == stored["dataset"]

    monkeypatch.setattr(
        live_regular,
        "verified_definition",
        lambda *_: replace(DEFINITION, model_digest="b" * 64),
    )
    with pytest.raises(ValueError, match="configuration differs"):
        live_regular.activate_regular(uri, approval_id, 1)
    regular_store.upsert_online_scoring_config.assert_not_called()
    monkeypatch.setattr(live_regular, "verified_definition", lambda *_: DEFINITION)
    with patch.object(
        live_review,
        "CRITERIA",
        (replace(CRITERIA[0], rubric="Changed prompt"), *CRITERIA[1:]),
    ), pytest.raises(ValueError, match="dataset and rubric"):
        live_regular.activate_regular(uri, approval_id, 1)
    regular_store.upsert_online_scoring_config.assert_not_called()

    window = Mock(return_value=time_ns() // 1_000_000 + 1000)
    monkeypatch.setattr(live_regular, "score_window", window)
    regular_id = live_regular.activate_regular(uri, approval_id, 1)
    window.assert_called_once()
    regular_store.upsert_online_scoring_config.assert_not_called()
    manifest = read_dict(client, regular_id, DEFINITION_ARTIFACT)
    assert manifest["selection"]["approval_run_id"] == approval_id
    assert manifest["mode"] == "regular"

    changed = replace(DEFINITION, mode="regular").scorers(f"gateway:/{ENDPOINT}")[0]
    store.register_scorer(experiment_id, changed)
    if changed.scorer_version == 1:
        # MLflow can deduplicate identical registrations. Replace the serialized scorer.
        changed.instructions += "\nChanged after validation."
        store.register_scorer(experiment_id, changed)
    with pytest.raises(
        ValueError, match="scorer definition differs|scorer versions differ"
    ):
        live_regular.activate_regular(uri, approval_id, 1)


def test_demo_validation_cannot_be_approved_or_activated(
    tracker, synthetic_judge, monkeypatch
):
    client, uri, _ = tracker
    review_id, queue_id = live_review.create_blind_review(client, "validation")
    _fill_reviews(queue_id)
    run_id, digest, report = live_review.evaluate_review(
        client, uri, review_id, ENDPOINT, DEFINITION.model
    )
    assert report["case_count"] == 10
    with pytest.raises(ValueError, match="fresh questions"):
        live_review.approve_review(client, uri, run_id, digest, REVIEWER)

    # A stored approval can originate outside the current approval command.
    experiment_id = client.get_run(run_id).info.experiment_id
    with evidence_run(client, experiment_id, live_review._APPROVAL_KIND) as approval_id:
        log_evidence(
            client,
            approval_id,
            live_review._APPROVAL_ARTIFACT,
            live_review._approval_payload(run_id, digest, report, REVIEWER),
        )
    monkeypatch.setattr(live_regular, "local_url", Mock())
    monkeypatch.setattr(live_regular, "verified_definition", lambda *_: DEFINITION)
    window = Mock(return_value=time_ns() // 1_000_000 + 1000)
    monkeypatch.setattr(live_regular, "score_window", window)
    with pytest.raises(ValueError, match="fresh questions"):
        live_regular.activate_regular(uri, approval_id, 1)
    window.assert_not_called()


def test_calibration_report_cannot_be_approved(tracker, synthetic_judge):
    client, uri, experiment_id = tracker
    review_id, queue_id = live_review.create_blind_review(client, "calibration")
    _fill_reviews(queue_id)
    run_id, digest, report = live_review.evaluate_review(
        client, uri, review_id, ENDPOINT, DEFINITION.model
    )
    assert report["split"] == "calibration"
    assert all(name.startswith("experimental_") for name in synthetic_judge)
    assert not MlflowTrackingStore(uri).list_scorers(experiment_id)
    with pytest.raises(ValueError, match="held-out validation report"):
        live_review.approve_review(client, uri, run_id, digest, REVIEWER)


def test_validation_rejects_transient_model_change_before_publishing(
    tracker, synthetic_judge, monkeypatch
):
    client, uri, _ = tracker
    review_id, queue_id = live_review.create_blind_review(client, "validation")
    _fill_reviews(queue_id)
    changed = replace(DEFINITION, model_digest="b" * 64)
    # The gateway returns to its initial version before the end of the batch.
    gateway = Mock(side_effect=[DEFINITION, DEFINITION, changed, DEFINITION])
    monkeypatch.setattr(live_review, "verified_definition", gateway)

    with pytest.raises(ValueError, match="Gateway model changed"):
        live_review.evaluate_review(client, uri, review_id, ENDPOINT, DEFINITION.model)

    assert len(synthetic_judge) == 1
    assert client.get_experiment_by_name(live_review._EVIDENCE_EXPERIMENT) is None


def test_local_regular_feedback_round_trips_with_exact_scorer_version(
    tracker, synthetic_judge
):
    client, uri, experiment_id = tracker
    definition = replace(DEFINITION, mode="regular")
    store = MlflowTrackingStore(uri)
    scorers = live_review.registered_scorers(
        store, experiment_id, definition, ENDPOINT, prepare=True
    )
    span = client.start_trace(
        "ChatCV /chat",
        inputs={"question": "Synthetic question"},
        experiment_id=experiment_id,
    )
    client.end_trace(
        span.trace_id,
        outputs={
            "answer": "Synthetic answer",
            "evidence": [{"position": 1, "text": "Evidence"}],
        },
    )
    trace = client.get_trace(span.trace_id, display=False)
    live_regular.score_trace(trace, scorers, definition, lambda: definition)
    saved = client.get_trace(span.trace_id, display=False).info.assessments
    assert len(saved) == 3
    assert {a.name for a in saved} == {s.name for s in scorers}
    assert all(a.metadata["mlflow.assessment.scorerVersion"] == "1" for a in saved)


def test_experimental_interrupt_records_closed_window(tracker, monkeypatch):
    client, uri, _ = tracker
    monkeypatch.setattr(live_pilot, "verified_definition", lambda *_: DEFINITION)
    ticks = iter([1000_000_000, 2000_000_000])
    monkeypatch.setattr(live_pilot, "time_ns", lambda: next(ticks))
    with live_pilot.experimental_scoring(uri, ENDPOINT) as run_id:
        assert client.get_run(run_id).info.status == "RUNNING"
        raise KeyboardInterrupt
    assert client.get_run(run_id).info.status == "FINISHED"
    manifest = read_dict(client, run_id, DEFINITION_ARTIFACT)
    assert manifest["selection"] == {"start_ms": 1000, "end_ms": 2000}
