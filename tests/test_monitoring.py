import torch

from anima_greyhound.monitoring import GreyhoundMonitor, Timer


def test_empty_snapshot_has_zero_counts():
    monitor = GreyhoundMonitor()
    snap = monitor.snapshot()
    assert snap.zoom.count == 0
    assert snap.detector.count == 0
    assert snap.grid.mean_offset == 0.0


def test_latency_percentiles():
    monitor = GreyhoundMonitor(window=10)
    for ms in range(10):
        monitor.observe_zoom(float(ms))
    snap = monitor.snapshot()
    assert snap.zoom.count == 10
    assert snap.zoom.max_ms == 9.0
    assert 4.0 <= snap.zoom.p50_ms <= 5.0
    assert snap.zoom.p95_ms == 9.0


def test_grid_stats_respect_identity():
    monitor = GreyhoundMonitor()
    identity = torch.zeros(1, 64, 64, 2)
    monitor.observe_grid(identity)
    snap = monitor.snapshot()
    assert snap.grid.mean_offset == 0.0
    assert snap.grid.max_offset == 0.0


def test_timer_measures_elapsed():
    with Timer() as t:
        sum_ = 0
        for i in range(1000):
            sum_ += i
    assert t.elapsed_ms >= 0.0
