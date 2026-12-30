"""Shared time intervals for simulation components."""

from math import isfinite
from typing import Callable


def integrate_time(
    duration: float,
    synchronization_interval: float,
    *advance_components: Callable[[float, float], None],
) -> None:
    """Advance each component over consecutive intervals in the supplied order.

    Times are in seconds. Each component may take smaller internal steps.
    """
    if not isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive.")
    if not isfinite(synchronization_interval) or synchronization_interval <= 0:
        raise ValueError("Synchronization interval must be finite and positive.")

    start = 0.0
    interval_index = 1
    while start < duration:
        stop = min(interval_index * synchronization_interval, duration)
        if stop <= start:
            raise RuntimeError("Synchronization interval cannot advance simulation time.")
        for advance in advance_components:
            advance(start, stop)
        start = stop
        interval_index += 1
