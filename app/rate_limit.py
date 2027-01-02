"""One bounded token bucket per generation caller, shared by all routes."""

from collections import OrderedDict
from collections.abc import Callable
from threading import Lock
from time import monotonic_ns

from app.config import RateLimitConfig

_SECOND = 1_000_000_000
_MINUTE = 60 * _SECOND


class GenerationLimiter:
    """Track when each bucket will be full, in nanoseconds scaled by RPM."""

    def __init__(
        self,
        policy: RateLimitConfig,
        *,
        clock: Callable[[], int] = monotonic_ns,
        capacity: int = 4096,
    ) -> None:
        if capacity < 1:
            raise ValueError("Limiter capacity must be positive")
        self._clock = clock
        self._rate = policy.requests_per_minute
        self._burst = policy.burst_limit * _MINUTE
        self._capacity = capacity
        self._full_at: OrderedDict[str, int] = OrderedDict()
        self._lock = Lock()

    def retry_after(self, key: str) -> int:
        """Charge one request or return a positive whole-second retry delay."""
        with self._lock:
            now = self._clock() * self._rate
            # Retire inactive keys in last-admission order. After one full
            # refill period even a completely drained bucket is safe to drop.
            while self._full_at:
                oldest = next(iter(self._full_at))
                if self._full_at[oldest] > now:
                    break
                del self._full_at[oldest]

            if key not in self._full_at and len(self._full_at) >= self._capacity:
                # Admission order differs from refill order after bursts.
                # Scan only on saturation and never discard a live budget.
                earliest = min(self._full_at, key=self._full_at.__getitem__)
                wait = self._full_at[earliest] - now
                if wait > 0:
                    return self._seconds(wait)
                del self._full_at[earliest]

            full_at = max(self._full_at.get(key, now), now) + _MINUTE
            wait = full_at - now - self._burst
            if wait > 0:
                return self._seconds(wait)
            self._full_at[key] = full_at
            self._full_at.move_to_end(key)
            return 0

    def _seconds(self, wait: int) -> int:
        second = self._rate * _SECOND
        return (wait + second - 1) // second
