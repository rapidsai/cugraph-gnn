"""Low-overhead component timing helpers for Walmart application runs."""

from collections import defaultdict
from contextlib import contextmanager
import time

import torch


class TimingAccumulator:
    """Accumulate component durations without changing synchronization."""

    def __init__(self):
        self._durations_ms = defaultdict(list)

    def add_ms(self, component, duration_ms):
        self._durations_ms[component].append(float(duration_ms))

    def total_ms(self, component):
        return sum(self._durations_ms.get(component, ()))

    def count(self, component):
        return len(self._durations_ms.get(component, ()))

    @contextmanager
    def measure_wall(self, component):
        start_ns = time.perf_counter_ns()
        try:
            yield
        finally:
            self.add_ms(component, (time.perf_counter_ns() - start_ns) / 1.0e6)

    def emit(self, *, rank, scope, backend, metric):
        for component in sorted(self._durations_ms):
            values = self._durations_ms[component]
            total_ms = sum(values)
            print(
                f"[perf][rank={rank}][scope={scope}] "
                f"backend={backend} metric={metric} component={component} "
                f"count={len(values)} total_ms={total_ms:.3f} "
                f"avg_ms={total_ms / len(values):.3f} "
                f"min_ms={min(values):.3f} max_ms={max(values):.3f}"
            )


class CudaEventAccumulator:
    """Record component CUDA events and resolve them after an existing sync."""

    def __init__(self, enabled=True):
        self._pending = []
        self._totals = TimingAccumulator()
        self.enabled = enabled

    @contextmanager
    def measure(self, component):
        if not self.enabled:
            yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self._pending.append((component, start, end))

    def collect_after_sync(self):
        """Resolve pending events only after the caller synchronized the device."""
        for component, start, end in self._pending:
            self._totals.add_ms(component, start.elapsed_time(end))
        self._pending.clear()

    def emit(self, *, rank, scope, backend):
        if self._pending:
            raise RuntimeError(
                "CUDA component timings must be collected after synchronization"
            )
        self._totals.emit(
            rank=rank,
            scope=scope,
            backend=backend,
            metric="cuda_elapsed",
        )
