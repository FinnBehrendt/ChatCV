"""Export live monitoring and replay saved cases through a local judge gateway."""

import argparse
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import mlflow
from mlflow import MlflowClient
from mlflow.entities import Feedback
from mlflow.exceptions import MlflowException
from mlflow.genai.scorers import Scorer

from app.monitoring.mlflow import JUDGE_INPUT_SCHEMA, LIVE_EXPERIMENT
from evaluation.datasets import content_hash
from evaluation.live_evidence import exact_scorer_versions, read_dict
from evaluation.live_export import (
    DEFAULT_FEEDBACK_GRACE,
    SCHEMA_VERSION,
    Judgment,
    LiveCase,
    TraceLosses,
    collect_export,
    live_traces,
    make_judgment,
    summarize,
)
from evaluation.live_judge import CRITERIA, DEFAULT_MODEL, RUBRIC_VERSION
from evaluation.live_pilot import (
    DEFINITION_ARTIFACT,
    REGULAR_RUN_KIND,
    local_url,
    verified_definition,
)
from evaluation.runtime import configure_environment


def _definition_manifest(
    client: MlflowClient, experiment_id: str, run_id: str
) -> dict[str, Any]:
    run = client.get_run(run_id)
    kinds = {"experimental-live-judge": "experimental", REGULAR_RUN_KIND: "regular"}
    mode = kinds.get(run.data.tags.get("chatcv.kind", ""))
    if (
        run.info.experiment_id != experiment_id
        or run.info.status != "FINISHED"
        or not mode
    ):
        raise ValueError(
            "Choose a finished judge definition run from the live experiment"
        )
    manifest = read_dict(client, run_id, DEFINITION_ARTIFACT)
    definition = {
        key: value
        for key, value in manifest.items()
        if key
        not in {"fingerprint", "gateway_endpoint", "scorer_versions", "selection"}
    }
    fingerprint = hashlib.sha256(
        json.dumps(definition, sort_keys=True).encode("utf-8")
    ).hexdigest()
    versions = manifest.get("scorer_versions")
    if (
        manifest.get("mode") != mode
        or not isinstance(manifest.get("model"), str)
        or not isinstance(manifest.get("model_digest"), str)
        or manifest.get("input_schema") != JUDGE_INPUT_SCHEMA
        or manifest.get("rubric_version") != RUBRIC_VERSION
        or manifest.get("fingerprint") != fingerprint
        or not isinstance(versions, dict)
        or set(versions)
        != {f"{mode}_{criterion.key}_{fingerprint[:16]}" for criterion in CRITERIA}
        or not exact_scorer_versions(versions)
    ):
        raise ValueError("Unsupported or incomplete live judge definition")
    selection = manifest.get("selection")
    if (
        not isinstance(selection, dict)
        or type(selection.get("start_ms")) is not int
        or type(selection.get("end_ms")) is not int
        or not 0 < selection["start_ms"] <= selection["end_ms"]
    ):
        raise ValueError(
            "Scoring selection window is missing or invalid; unscoped legacy runs cannot be exported"
        )
    if mode == "regular" and run.data.tags.get(
        "chatcv.evidence_sha256"
    ) != content_hash(manifest):
        raise ValueError("Regular scoring selection or activation window is invalid")
    return manifest


def _write_bundle(
    destination: Path, records: Iterable[dict[str, Any]], metrics: dict[str, Any]
) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "cases.jsonl").open("x", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    (destination / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def export_live_cases(
    tracking_uri: str,
    run_id: str,
    destination: Path,
    *,
    as_of: datetime,
    grace: timedelta = DEFAULT_FEEDBACK_GRACE,
    losses: TraceLosses | None = None,
) -> None:
    local_url(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(LIVE_EXPERIMENT)
    if experiment is None:
        raise ValueError("The live monitoring experiment does not exist")
    manifest = _definition_manifest(client, experiment.experiment_id, run_id)
    traces = live_traces(client, experiment.experiment_id)
    selection = manifest["selection"]
    traces = (
        trace
        for trace in traces
        if selection["start_ms"] <= trace.info.request_time < selection["end_ms"]
    )
    cases, metrics = collect_export(
        traces,
        manifest,
        run_id=run_id,
        as_of=as_of,
        grace=grace,
        losses=losses,
    )
    _write_bundle(
        destination, (case.model_dump(mode="json") for case in cases), metrics
    )


def load_cases(source: Path) -> list[LiveCase]:
    cases = []
    ids = set()
    with source.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            try:
                case = LiveCase.model_validate_json(line)
                if case.versions.judge_input_schema not in (None, JUDGE_INPUT_SCHEMA):
                    raise ValueError("Unsupported source judge input schema")
                if case.request_id in ids:
                    raise ValueError("Duplicate request ID")
            except ValueError as error:
                raise ValueError(
                    f"Invalid live case on line {number}: {error}"
                ) from error
            ids.add(case.request_id)
            cases.append(case)
    return cases


def replay_cases(
    cases: list[LiveCase],
    scorers: Mapping[str, Callable[..., Feedback] | Scorer],
    *,
    judge_definition: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate the saved inputs and keep the source assessments alongside replay."""
    records = []
    judgments = []
    for case in cases:
        available = {passage.position for passage in case.passages}
        fresh = {}
        for criterion in CRITERIA:
            try:
                feedback = scorers[criterion.key](
                    inputs={"question": case.question},
                    outputs={
                        "answer": case.answer,
                        "evidence": [
                            {"position": passage.position, "text": passage.text}
                            for passage in case.passages
                        ],
                    },
                )
            except Exception as error:  # noqa: BLE001
                # A failed judge call must leave other cases and criteria replayable.
                # Error messages can include the model request or response.
                fresh[criterion.key] = Judgment(
                    status="error", error_code=type(error).__name__
                )
            else:
                fresh[criterion.key] = (
                    make_judgment(criterion, feedback, available)
                    if isinstance(feedback, Feedback)
                    else Judgment(status="invalid")
                )
        record = case.model_dump(mode="json")
        record["replay_judge"] = {
            criterion: judgment.model_dump(mode="json")
            for criterion, judgment in fresh.items()
        }
        record["replay_judge_fingerprint"] = (judge_definition or {}).get("fingerprint")
        records.append(record)
        judgments.append(fresh)
    return records, {
        "schema_version": SCHEMA_VERSION,
        "replayed_cases": len(cases),
        "judge_definition": judge_definition,
        "criteria": summarize(judgments, scope="replayed_cases"),
    }


def _replay(args: argparse.Namespace) -> None:
    cases = load_cases(args.cases)
    if not cases:
        records, metrics = replay_cases([], {}, judge_definition=None)
    else:
        definition = verified_definition(
            args.gateway_uri, args.gateway_endpoint, args.model
        )
        manifest = {**definition.manifest(), "fingerprint": definition.fingerprint}
        # Only the replay gateway is used. Do not start a run, register a scorer
        # or allow MLflow's judge instrumentation to export traces.
        mlflow.set_tracking_uri(args.gateway_uri)
        mlflow.tracing.disable()
        scorers = {
            criterion.key: scorer
            for criterion, scorer in zip(
                CRITERIA,
                definition.scorers(f"gateway:/{args.gateway_endpoint}"),
                strict=True,
            )
        }
        records, metrics = replay_cases(cases, scorers, judge_definition=manifest)
    _write_bundle(args.output, records, metrics)


def _nonnegative(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("Use a nonnegative count or number of seconds")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser(
        "export", help="Export portable JSONL and observed metrics"
    )
    export.add_argument(
        "--tracking-uri", required=True, help="Local live source tracker"
    )
    export.add_argument(
        "--judge-run-id", required=True, help="Live judge definition run"
    )
    export.add_argument(
        "--feedback-grace-seconds",
        type=_nonnegative,
        default=int(DEFAULT_FEEDBACK_GRACE.total_seconds()),
        help="Time after request completion before absent feedback is missing (default: %(default)s)",
    )
    for option in ("queue-dropped", "export-failed", "discarded-at-shutdown"):
        export.add_argument(
            f"--{option}",
            type=_nonnegative,
            help="Optional observed count from the corresponding app logs",
        )
    replay = commands.add_parser(
        "replay", help="Score saved cases without the source tracker"
    )
    replay.add_argument(
        "--cases", required=True, type=Path, help="Exported cases.jsonl"
    )
    replay.add_argument(
        "--gateway-uri", required=True, help="Separate local MLflow replay gateway"
    )
    replay.add_argument("--gateway-endpoint", required=True)
    replay.add_argument("--model", default=DEFAULT_MODEL)
    for command in (export, replay):
        command.add_argument(
            "--output", required=True, type=Path, help="New bundle directory"
        )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output directory")

    configure_environment()
    try:
        if args.command == "export":
            export_live_cases(
                args.tracking_uri,
                args.judge_run_id,
                args.output,
                as_of=datetime.now(UTC),
                grace=timedelta(seconds=args.feedback_grace_seconds),
                losses=TraceLosses(
                    queue_dropped=args.queue_dropped,
                    export_failed=args.export_failed,
                    discarded_at_shutdown=args.discarded_at_shutdown,
                ),
            )
        else:
            _replay(args)
    except (TypeError, ValueError, OSError, MlflowException, httpx.HTTPError) as error:
        parser.error(str(error))
    print(f"Saved {args.command} bundle to {args.output}")


if __name__ == "__main__":
    main()
