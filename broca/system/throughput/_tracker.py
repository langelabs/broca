"""Accumulate pipeline work in a bounded history without a sampling thread."""

from collections import deque
from threading import Lock
from time import monotonic, time

from ._types import HISTORY_SECONDS, ThroughputHistory, ThroughputSample, ThroughputUnit


class ThroughputTracker:
    """Keep the most recent completed seconds for one pipeline instance."""

    def __init__(self, *, model_id: str, unit: ThroughputUnit) -> None:
        """Anchor Unix timestamps to the monotonic clock at pipeline creation.

        :param model_id: Identifier of the pipeline's configured model.
        :param unit: Rate unit used to express the bucket totals.
        """
        started_at = time()
        self._clock_offset = started_at - monotonic()
        self._second = int(started_at)
        self._value = 0.0
        self._samples: deque[ThroughputSample] = deque(maxlen=HISTORY_SECONDS)
        self._model_id = model_id
        self._unit = unit
        self._lock = Lock()

    def record(self, value: int | float) -> None:
        """Accumulate a nonnegative amount of work in the current second.

        :param value: Completed work in the pipeline's unit.
        """
        with self._lock:
            self._advance()
            self._value += value

    def snapshot(self) -> ThroughputHistory:
        """Read an independent list of completed seconds, including idle time.

        :returns: The latest history in chronological order.
        """
        with self._lock:
            self._advance()
            samples = list(self._samples)
        return ThroughputHistory(
            model_id=self._model_id, unit=self._unit, samples=samples
        )

    def _advance(self) -> None:
        """Close elapsed seconds under the tracker lock, skipping expired buckets."""
        now = int(monotonic() + self._clock_offset)
        if now == self._second:
            return
        for second in range(max(self._second, now - HISTORY_SECONDS), now):
            self._samples.append(
                ThroughputSample(
                    second_started_at=second,
                    value=self._value if second == self._second else 0,
                )
            )
        self._second = now
        self._value = 0.0
