"""Latency budget shared by all agents (anytime behaviour).

Real-time production rule: a late answer is a wrong answer. Every agent that can spend time (router awarding experts,
aggregator opening a debate) asks the Deadline first and degrades gracefully (fewer experts, no debate, no optional caption)
instead of overrunning. Decisions made under pressure are flagged `degraded`, never silently weaker.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional

CHEAP_MS = 20.0  # experts estimated below this (pixel, geometry) are always affordable: they cost ~nothing


class Deadline:
    def __init__(self, budget_ms: Optional[float] = None, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._t0 = clock()
        self.budget_ms = budget_ms

    @property
    def limited(self) -> bool:
        return self.budget_ms is not None

    def elapsed_ms(self) -> float:
        return (self._clock() - self._t0) * 1000.0

    def remaining_ms(self) -> float:
        return math.inf if self.budget_ms is None else self.budget_ms - self.elapsed_ms()

    def expired(self) -> bool:
        return self.remaining_ms() <= 0.0
