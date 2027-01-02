"""Deterministic admission and saturation tests. No network or real inference."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from app.config import RateLimitConfig
from app.rate_limit import GenerationLimiter


@pytest.mark.parametrize("field", ["requests_per_minute", "burst_limit"])
def test_invalid_policy(field):
    with pytest.raises(ValidationError):
        RateLimitConfig(**{field: 0})


def test_fractional_refill_and_idle_cap():
    now = 0
    limiter = GenerationLimiter(
        RateLimitConfig(requests_per_minute=20, burst_limit=2), clock=lambda: now
    )
    assert [limiter.retry_after("a") for _ in range(3)] == [0, 0, 3]
    assert limiter.retry_after("b") == 0
    now = 2_999_999_999
    assert limiter.retry_after("a") == 1
    now += 1
    assert limiter.retry_after("a") == 0
    assert limiter.retry_after("a") == 3
    now += 100_000_000_000
    assert [limiter.retry_after("a") for _ in range(3)] == [0, 0, 3]


def test_full_table_does_not_evict_live_budgets():
    now = 0
    limiter = GenerationLimiter(
        RateLimitConfig(burst_limit=1), clock=lambda: now, capacity=2
    )
    assert [limiter.retry_after(key) for key in "abca"] == [0, 0, 3, 3]
    now += 3_000_000_000
    assert limiter.retry_after("c") == 0


def test_parallel_load_cannot_overdraw():
    now = 0
    limiter = GenerationLimiter(
        RateLimitConfig(requests_per_minute=100), clock=lambda: now
    )
    with ThreadPoolExecutor(max_workers=32) as pool:
        for expected in [5, 1, 5]:
            waits = list(pool.map(limiter.retry_after, ["same"] * 1000))
            assert waits.count(0) == expected
            assert waits.count(1) == 1000 - expected
            now += 600_000_000 if expected == 5 else 60_000_000_000


def test_full_table_uses_earliest_refill_even_after_a_large_burst():
    now = 0
    limiter = GenerationLimiter(
        RateLimitConfig(requests_per_minute=20, burst_limit=5),
        clock=lambda: now,
        capacity=2,
    )
    assert [limiter.retry_after("heavy") for _ in range(5)] == [0] * 5
    assert limiter.retry_after("light") == 0
    assert limiter.retry_after("new") == 3
    now = 3_000_000_000
    assert limiter.retry_after("new") == 0
    assert limiter.retry_after("heavy") == 0
    assert limiter.retry_after("heavy") == 3
