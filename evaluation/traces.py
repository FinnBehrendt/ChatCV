"""Read captured ChatCV answers, retrieved passages and human assessments."""

from typing import Any

from mlflow.entities import AssessmentSourceType, Feedback, Span, Trace, TraceState


def root_span(trace: Trace) -> Span:
    """Read the top-level span consistently for review, scoring and metrics."""
    root = next((span for span in trace.data.spans if span.parent_id is None), None)
    if root is None:
        raise ValueError(f"Trace {trace.trace_id} has no root span")
    return root


def reviewed_case_record(trace: Trace) -> dict[str, Any]:
    """Read a reference question, its result, and its current human feedback."""
    root = root_span(trace)
    inputs = root.inputs
    outputs = root.outputs if isinstance(root.outputs, dict) else {}
    reviews = [
        {
            "name": feedback.name,
            "value": feedback.value,
            "rationale": feedback.rationale,
        }
        for feedback in trace.search_assessments(type="feedback")
        if isinstance(feedback, Feedback)
        and feedback.source.source_type == AssessmentSourceType.HUMAN
    ]
    record = {
        "case_id": inputs["case_id"],
        "answerability": inputs.get("answerability"),
        "question": inputs["question"],
        "expected_facts": inputs["expected_facts"],
        "expected_evidence": inputs.get("expected_evidence"),
        "answer": outputs.get("answer"),
        "evidence": outputs.get("evidence", []),
        "reviews": reviews,
    }
    for key in ("passages", "context"):
        if key in outputs:
            record[key] = outputs[key]
    for key in ("configuration", "expected_gap", "split", "origin"):
        if key in inputs:
            record[key] = inputs[key]
    if trace.info.state != TraceState.OK:
        record["trace_state"] = str(trace.info.state)
    if outputs.get("error"):
        record["execution_error"] = outputs["error"]
    return record
