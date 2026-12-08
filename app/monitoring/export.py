"""Bound the handoff from the HTTP request to the live trace exporter."""

from collections import deque
from collections.abc import Callable
from threading import Condition, Thread

from app.monitoring.chat import ChatReport
from app.utils.logging_config import main_logger


class ChatReportExporter:
    """One worker with at most capacity waiting reports and one active export."""

    def __init__(
        self, export: Callable[[ChatReport], None], *, capacity: int = 32
    ) -> None:
        self._export = export
        self._capacity = capacity
        self._pending: deque[ChatReport] = deque()
        self._condition = Condition()
        self._closed = False
        self._dropped = 0
        self._failed = 0
        self._worker = Thread(target=self._run, name="chat-trace-export", daemon=True)
        self._worker.start()

    def receive(self, report: ChatReport) -> None:
        with self._condition:
            if self._closed or len(self._pending) >= self._capacity:
                self._dropped += 1
                return
            self._pending.append(report)
            self._condition.notify()

    def _run(self) -> None:
        reported_drops = 0
        unavailable = False
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending)
                if self._closed:
                    return
                report = self._pending.popleft()
                dropped = self._dropped
            if dropped != reported_drops:
                main_logger.warning(
                    "Chat trace queue full (total dropped: %d)", dropped
                )
                reported_drops = dropped
            try:
                self._export(report)
            except Exception:  # noqa: BLE001
                # Transport exceptions can include the destination or report contents.
                with self._condition:
                    self._failed += 1
                    failures = self._failed
                if not unavailable or failures & (failures - 1) == 0:
                    main_logger.warning(
                        "Chat trace export failed (total failed: %d)", failures
                    )
                unavailable = True
            else:
                if unavailable:
                    main_logger.info("Chat trace export recovered")
                    unavailable = False

    def close(self, timeout: float = 0.5) -> None:
        """Discard queued reports and give the in-flight export a limited grace period."""
        with self._condition:
            self._closed = True
            abandoned = len(self._pending)
            self._pending.clear()
            self._condition.notify()
        self._worker.join(timeout)
        unfinished = self._worker.is_alive()
        with self._condition:
            dropped, failed = self._dropped, self._failed
        if abandoned or dropped or failed or unfinished:
            main_logger.warning(
                "Chat trace exporter stopped (queue drops: %d, export failures: %d, "
                "discarded at shutdown: %d, worker still active: %s)",
                dropped,
                failed,
                abandoned,
                unfinished,
            )
