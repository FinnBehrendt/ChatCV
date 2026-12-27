"""Quality distributions and coverage for live and replayed judgments."""

from collections import Counter
from typing import Any

from evaluation.judges.live import CRITERIA
from evaluation.monitoring.cases import FeedbackStatus, Judgment

STATUSES: tuple[FeedbackStatus, ...] = (
    "pending",
    "missing",
    "error",
    "invalid",
    "valid",
)
NON_APPLICABLE = {"no_factual_claims", "not_applicable"}


def summarize(judgments: list[dict[str, Judgment]], *, scope: str) -> dict[str, Any]:
    total = len(judgments)
    per_criterion = {}
    for criterion in CRITERIA:
        results = [case[criterion.key] for case in judgments]
        statuses = Counter(result.status for result in results)
        labels = Counter(result.value for result in results if result.status == "valid")
        applicable = sum(
            labels[label] for label in criterion.labels if label not in NON_APPLICABLE
        )
        per_criterion[criterion.key] = {
            "statuses": {status: statuses[status] for status in STATUSES},
            "coverage": ratio(statuses["valid"], total, scope),
            "categories": {label: labels[label] for label in criterion.labels},
            "quality_distribution": {
                label: ratio(labels[label], applicable, "applicable_valid_judgments")
                for label in criterion.labels
                if label not in NON_APPLICABLE
            },
        }
    return per_criterion


def ratio(count: int, total: int, scope: str) -> dict[str, Any]:
    result = {"numerator": count, "denominator": total, "scope": scope}
    if total:
        return {**result, "rate": count / total}
    return result
