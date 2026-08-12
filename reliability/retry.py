"""
Retry with exponential backoff + full jitter.

The important part is `classify_error`: retrying a 400 Bad Request forever is
worse than failing fast, so errors are split into retryable (429, 5xx,
timeouts, connection resets) and terminal (auth failure, malformed request).
Only retryable errors consume attempts.

Backoff uses FULL jitter (random between 0 and the capped exponential delay)
rather than fixed backoff, because synchronized retries from many workers are
what turn a brief upstream blip into a thundering herd.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

T = TypeVar("T")

RETRYABLE_MARKERS = (
    "rate_limit", "429", "overloaded", "529", "500", "502", "503", "504",
    "timeout", "timed out", "connection reset", "connection error",
    "temporarily unavailable", "apiconnectionerror", "internalservererror",
)
TERMINAL_MARKERS = (
    "authentication", "invalid_api_key", "401", "403", "permission",
    "invalid_request", "400", "not_found", "404", "budget",
)


class RetryExhausted(RuntimeError):
    def __init__(self, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"Retry exhausted after {attempts} attempts: {last_error!r}")
        self.attempts = attempts
        self.last_error = last_error


def classify_error(err: BaseException) -> str:
    text = f"{type(err).__name__} {err}".lower()
    for m in TERMINAL_MARKERS:
        if m in text:
            return "terminal"
    for m in RETRYABLE_MARKERS:
        if m in text:
            return "retryable"
    return "unknown"


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    retry_unknown: bool = True

    def delay_for(self, attempt: int) -> float:
        capped = min(self.max_delay_s, self.base_delay_s * (2 ** attempt))
        return random.uniform(0, capped)  # full jitter


def with_retry(
    fn: Callable[[], T],
    policy: RetryPolicy | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    policy = policy or RetryPolicy()
    last: BaseException | None = None

    for attempt in range(policy.max_attempts):
        try:
            return fn()
        except BaseException as e:  # noqa: BLE001 - deliberate boundary
            kind = classify_error(e)
            last = e
            if kind == "terminal":
                raise
            if kind == "unknown" and not policy.retry_unknown:
                raise
            if attempt == policy.max_attempts - 1:
                break
            d = policy.delay_for(attempt)
            if on_retry:
                on_retry(attempt + 1, e, d)
            sleep(d)

    assert last is not None
    raise RetryExhausted(policy.max_attempts, last)
