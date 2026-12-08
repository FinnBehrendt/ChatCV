"""Send allowlisted chat spans to an isolated MLflow experiment via OTLP/HTTP."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import httpx
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.common.v1.common_pb2 import (
    AnyValue,
    ArrayValue,
    KeyValue,
    KeyValueList,
)
from opentelemetry.proto.trace.v1.trace_pb2 import Span, Status

if TYPE_CHECKING:
    from app.monitoring.chat import ChatReport

LIVE_EXPERIMENT = "ChatCV Live Monitoring"
SPAN_NAME = "ChatCV /chat"
JUDGE_INPUT_SCHEMA = "numbered-passages-v1"
JUDGE_INPUT_TAG = "chatcv.judge_input_schema"
EVIDENCE_SOURCES_ATTRIBUTE = "chatcv.evidence_sources"
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _text(key: str, value: str) -> KeyValue:
    return KeyValue(key=key, value=AnyValue(string_value=value))


def _object(*fields: KeyValue) -> AnyValue:
    return AnyValue(kvlist_value=KeyValueList(values=fields))


def _trace_payload(report: ChatReport) -> bytes:
    elapsed = report.started_at - EPOCH
    start_ns = (
        (elapsed.days * 86_400 + elapsed.seconds) * 1_000_000 + elapsed.microseconds
    ) * 1_000
    tags = {
        "mlflow.traceName": SPAN_NAME,
        "chatcv.outcome": report.outcome,
        "chatcv.selected": str(report.selected).lower(),
        "chatcv.selection_reason": report.selection_reason,
    }
    if report.company is not None:
        tags["chatcv.company"] = report.company

    attributes = [
        _text("mlflow.spanType", "CHAIN"),
        _text("chatcv.request_id", report.request_id),
        _text("chatcv.chat_model", report.versions.chat_model),
        _text("chatcv.embedding_model", report.versions.embedding_model),
        _text("chatcv.rag_config_fingerprint", report.versions.rag_config_fingerprint),
        *(_text(f"mlflow.traceTag.{key}", value) for key, value in tags.items()),
    ]
    if report.selected and (content := report.content) is not None:
        # Native MLflow judges interpolate root inputs and outputs. Keep source
        # labels in a span attribute so they remain available for human review.
        passages = [
            _object(
                KeyValue(key="position", value=AnyValue(int_value=passage.position)),
                _text("text", passage.text),
            )
            for passage in content.evidence
        ]
        sources = [
            _text(str(passage.position), passage.source)
            for passage in content.evidence
            if passage.source is not None
        ]
        attributes += [
            _text(f"mlflow.traceTag.{JUDGE_INPUT_TAG}", JUDGE_INPUT_SCHEMA),
            KeyValue(key=EVIDENCE_SOURCES_ATTRIBUTE, value=_object(*sources)),
            KeyValue(
                key="mlflow.spanInputs",
                value=_object(_text("question", content.question)),
            ),
            KeyValue(
                key="mlflow.spanOutputs",
                value=_object(
                    _text("answer", content.answer),
                    KeyValue(
                        key="evidence",
                        value=AnyValue(array_value=ArrayValue(values=passages)),
                    ),
                ),
            ),
        ]

    # Use the request UUID as the OTLP trace ID so it stays stable across child spans.
    request = ExportTraceServiceRequest()
    spans = request.resource_spans.add().scope_spans.add().spans
    spans.append(
        Span(
            name=SPAN_NAME,
            trace_id=UUID(report.request_id).bytes,
            span_id=uuid4().bytes[:8],
            kind=Span.SPAN_KIND_SERVER,
            start_time_unix_nano=start_ns,
            end_time_unix_nano=start_ns + round(report.latency_ms * 1_000_000),
            status=Status(
                code=(
                    Status.STATUS_CODE_OK
                    if report.outcome == "completed"
                    else Status.STATUS_CODE_ERROR
                )
            ),
            attributes=attributes,
        )
    )
    return request.SerializeToString()


class MlflowChatTraceSink:
    """Resolve the dedicated experiment lazily and wait for an OTLP acknowledgement."""

    def __init__(self, tracking_uri: str) -> None:
        self._tracking_uri = tracking_uri.rstrip("/")

    def __call__(self, report: ChatReport) -> None:
        # Keep HTTP policy local to this sink. Offline tooling may configure its
        # own tracking URI, retries, or tracing provider in the same process.
        url = httpx.URL(self._tracking_uri)
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("Invalid live monitoring tracking URI")
        with httpx.Client(base_url=url, timeout=2.0, trust_env=False) as client:
            # Resolve by name on each export. A restarted server may have a
            # different store, where an old experiment ID could point elsewhere.
            lookup = client.get(
                "api/2.0/mlflow/experiments/get-by-name",
                params={"experiment_name": LIVE_EXPERIMENT},
            ).raise_for_status()
            experiment = lookup.json()["experiment"]
            if experiment["lifecycle_stage"] != "active":
                raise RuntimeError("The live monitoring experiment is inactive")
            response = client.post(
                "v1/traces",
                content=_trace_payload(report),
                headers={
                    "Content-Type": "application/x-protobuf",
                    "X-MLflow-Experiment-Id": experiment["experiment_id"],
                },
            ).raise_for_status()
            if response.headers.get("content-type") != "application/x-protobuf":
                raise RuntimeError("Unexpected MLflow OTLP response")
            ack = ExportTraceServiceResponse.FromString(response.content)
            if ack.partial_success.rejected_spans or ack.partial_success.error_message:
                raise RuntimeError("MLflow reported a partial trace export")
