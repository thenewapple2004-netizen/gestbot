"""Frame-rate measurement with a monotonic high-resolution clock."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable


class FpsMeter:
    """Frames per second over the last `window` ticks.

    time.perf_counter never jumps backwards, unlike the wall clock.
    """

    def __init__(self, window: int = 30, clock: Callable[[], float] = time.perf_counter):
        if window < 2:
            raise ValueError("window must be at least 2")
        self._clock = clock
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        self._times.append(self._clock())
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        # N time stamps mark N - 1 frame intervals.
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0
