"""Request-local stage transitions shared with inference worker threads."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import Literal

Stage = Literal["request", "retrieval", "answer", "summary", "history"]
Status = Literal["active", "completed", "skipped", "failed", "cancelled"]
reporter: ContextVar[Callable[[Stage, Status], None] | None] = ContextVar(
    "reporter", default=None
)


def report(stage: Stage, status: Status) -> None:
    publish = reporter.get()
    if publish is not None:
        publish(stage, status)
