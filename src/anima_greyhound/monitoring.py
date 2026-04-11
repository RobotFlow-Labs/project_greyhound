"""Runtime monitoring for the GREYHOUND inference path.

Paper Table 7 highlights latency and cost. For Shenzhen deployments we need
to know:
    - detector wall-clock latency (ms)
    - zoom transform latency (ms)
    - grid divergence (how far the predicted grid is from the identity
      uniform grid — a proxy for how hard the OffsetNet is working)

Everything is logged in-process to a rolling dictionary. The dictionary is
intentionally tiny so we can emit it verbatim to Prometheus or a structured
logger without any serializer dance.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque

import torch


@dataclass(slots=True)
class LatencyStats:
    count: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    max_ms: float = 0.0


@dataclass(slots=True)
class GridStats:
    mean_offset: float = 0.0
    max_offset: float = 0.0


@dataclass(slots=True)
class MonitorSnapshot:
    zoom: LatencyStats = field(default_factory=LatencyStats)
    detector: LatencyStats = field(default_factory=LatencyStats)
    grid: GridStats = field(default_factory=GridStats)


class GreyhoundMonitor:
    def __init__(self, window: int = 256) -> None:
        self.window = window
        self._zoom_times: Deque[float] = deque(maxlen=window)
        self._detector_times: Deque[float] = deque(maxlen=window)
        self._grid_mean: Deque[float] = deque(maxlen=window)
        self._grid_max: Deque[float] = deque(maxlen=window)

    def observe_zoom(self, elapsed_ms: float) -> None:
        self._zoom_times.append(float(elapsed_ms))

    def observe_detector(self, elapsed_ms: float) -> None:
        self._detector_times.append(float(elapsed_ms))

    def observe_grid(self, grid: torch.Tensor) -> None:
        """Measure how far ``grid`` deviates from the identity uniform grid."""
        if grid.numel() == 0:
            return
        with torch.no_grad():
            abs_vals = grid.abs()
            self._grid_mean.append(float(abs_vals.mean()))
            self._grid_max.append(float(abs_vals.max()))

    @staticmethod
    def _percentile(values: Deque[float], q: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        k = max(0, min(len(ordered) - 1, int(math.ceil(q * len(ordered))) - 1))
        return ordered[k]

    def _stats(self, values: Deque[float]) -> LatencyStats:
        if not values:
            return LatencyStats()
        mean = sum(values) / len(values)
        return LatencyStats(
            count=len(values),
            mean_ms=mean,
            p50_ms=self._percentile(values, 0.5),
            p95_ms=self._percentile(values, 0.95),
            max_ms=max(values),
        )

    def snapshot(self) -> MonitorSnapshot:
        return MonitorSnapshot(
            zoom=self._stats(self._zoom_times),
            detector=self._stats(self._detector_times),
            grid=GridStats(
                mean_offset=(
                    sum(self._grid_mean) / len(self._grid_mean)
                    if self._grid_mean
                    else 0.0
                ),
                max_offset=max(self._grid_max) if self._grid_max else 0.0,
            ),
        )


class Timer:
    """Tiny context manager that records wall-clock ms."""

    def __init__(self) -> None:
        self.elapsed_ms = 0.0
        self._start = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_exc) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
