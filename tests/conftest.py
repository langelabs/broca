"""Shared fixtures for Broca tests."""

from collections.abc import Callable
from time import monotonic

import pytest


@pytest.fixture
def throughput_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Install deterministic clocks for throughput instrumentation.

    :param monkeypatch: Replace the clocks used when constructing trackers.
    :returns: A function to advance the monotonic clock by a number of seconds.
    """
    from broca.system.throughput import _tracker

    now = monotonic()
    monkeypatch.setattr(_tracker, "monotonic", lambda: now)
    monkeypatch.setattr(_tracker, "time", lambda: 1_800_000_000.0)

    def advance(seconds: float) -> None:
        """Advance the tracker clock by the given elapsed seconds.

        :param seconds: Elapsed monotonic time.
        """
        nonlocal now
        now += seconds

    return advance
