"""Stage-level latency profiler. Edge work is about numbers: always measure per stage."""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np


class Profiler:
    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._counters: dict[str, int] = defaultdict(int)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self._samples[name].append((time.perf_counter() - start) * 1000.0)

    def record(self, name: str, ms: float) -> None:
        self._samples[name].append(float(ms))

    def incr(self, counter: str, n: int = 1) -> None:
        self._counters[counter] += n

    def counter(self, name: str) -> int:
        return self._counters.get(name, 0)

    def reset(self) -> None:
        self._samples.clear()
        self._counters.clear()

    def summary(self) -> dict[str, Any]:
        stages = {}
        for name, values in sorted(self._samples.items()):
            arr = np.asarray(values, dtype=np.float64)
            stages[name] = {
                "count": int(arr.size),
                "mean_ms": round(float(arr.mean()), 3),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "max_ms": round(float(arr.max()), 3),
                "total_ms": round(float(arr.sum()), 3),
            }
        return {"stages": stages, "counters": dict(self._counters)}

    def format_table(self) -> str:
        data = self.summary()
        lines = [f"{'stage':<24}{'n':>6}{'mean':>10}{'p50':>10}{'p95':>10}{'max':>10}  (ms)"]
        for name, s in data["stages"].items():
            lines.append(
                f"{name:<24}{s['count']:>6}{s['mean_ms']:>10.2f}{s['p50_ms']:>10.2f}"
                f"{s['p95_ms']:>10.2f}{s['max_ms']:>10.2f}"
            )
        for name, value in data["counters"].items():
            lines.append(f"counter {name}: {value}")
        return "\n".join(lines)
