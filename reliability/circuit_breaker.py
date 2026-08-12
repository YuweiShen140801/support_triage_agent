"""
Circuit breaker (closed -> open -> half-open).

Retries alone are not enough: if an upstream dependency is genuinely down,
retrying every call still burns latency and quota on requests that cannot
succeed. The breaker trips after `failure_threshold` consecutive failures,
rejects calls immediately for `recovery_timeout_s`, then allows a limited
number of trial calls through (half-open) before fully closing again.
"""
from __future__ import annotations

import time
from enum import Enum
from typing import Callable, TypeVar

T = TypeVar("T")


class State(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpen(RuntimeError):
    pass


class CircuitBreaker:
    def __init__(
        self,
        name: str = "default",
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
        half_open_max_calls: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock
        self.state = State.CLOSED
        self.consecutive_failures = 0
        self.opened_at: float | None = None
        self._half_open_calls = 0
        self.trips = 0

    def _maybe_half_open(self) -> None:
        if self.state is State.OPEN and self.opened_at is not None:
            if self._clock() - self.opened_at >= self.recovery_timeout_s:
                self.state = State.HALF_OPEN
                self._half_open_calls = 0

    def allow(self) -> bool:
        self._maybe_half_open()
        if self.state is State.CLOSED:
            return True
        if self.state is State.OPEN:
            return False
        return self._half_open_calls < self.half_open_max_calls

    def on_success(self) -> None:
        if self.state is State.HALF_OPEN:
            self.state = State.CLOSED
            self.opened_at = None
        self.consecutive_failures = 0

    def on_failure(self) -> None:
        self.consecutive_failures += 1
        if self.state is State.HALF_OPEN:
            self._trip()
        elif self.consecutive_failures >= self.failure_threshold:
            self._trip()

    def _trip(self) -> None:
        self.state = State.OPEN
        self.opened_at = self._clock()
        self.trips += 1

    def call(self, fn: Callable[[], T]) -> T:
        if not self.allow():
            raise CircuitOpen(
                f"Circuit '{self.name}' is {self.state.value}; rejecting call "
                f"(retry after {self.recovery_timeout_s}s)"
            )
        if self.state is State.HALF_OPEN:
            self._half_open_calls += 1
        try:
            result = fn()
        except BaseException:
            self.on_failure()
            raise
        self.on_success()
        return result

    def snapshot(self) -> dict:
        return {
            "name": self.name,
            "state": self.state.value,
            "consecutive_failures": self.consecutive_failures,
            "trips": self.trips,
        }
