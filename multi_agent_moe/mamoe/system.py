"""Wires the agents together and runs one multi-agent episode. This is the composition root of mamoe."""
from __future__ import annotations

import time
from collections import Counter
from typing import Optional, Sequence

import numpy as np

from mamoe.agents.aggregator import Aggregator
from mamoe.agents.coordinator import Coordinator
from mamoe.agents.critic import Critic
from mamoe.agents.router import Reliability, Router
from mamoe.blackboard import Blackboard, Region
from mamoe.budget import Deadline
from mamoe.bus import MessageBus
from mamoe.config import SystemConfig
from mamoe.experts.base import Expert
from mamoe.messages import Perf
from mamoe.report import RegionReport, Report, decision_dict


def _rss_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except Exception:  # psutil is optional
        return None


class MultiAgentSystem:
    """Holds the experts (expensive to build) and the gate's learned reliability; `run` can be called many times."""

    def __init__(self, experts: Sequence[Expert], cfg: SystemConfig) -> None:
        self.experts = list(experts)
        self.cfg = cfg
        self.reliability = Reliability(cfg.reliability.strength)

    def run(self, image: np.ndarray, regions: Sequence[Region], aspects: Sequence[str], with_caption: bool = True,
            budget_ms: Optional[float] = None, deadline: Optional[Deadline] = None) -> Report:
        board = Blackboard(image, list(regions))
        bus = MessageBus(self.cfg.max_messages)
        deadline = deadline or Deadline(budget_ms)
        coordinator = Coordinator("coordinator", board)
        router = Router("router", self.cfg.routing, [e.name for e in self.experts], self.reliability, deadline=deadline)
        aggregator = Aggregator("aggregator", self.cfg.aggregation, deadline=deadline)
        critic = Critic("critic", board)
        for agent in (coordinator, router, *self.experts, aggregator, critic):
            bus.register(agent)
        for e in self.experts:
            e.board = board
        before = {e.name: e.stats() for e in self.experts}

        job_aspects = list(dict.fromkeys(list(aspects) + (["caption"] if with_caption else [])))
        start, cpu_start = time.perf_counter(), time.process_time()
        bus.send("user", "coordinator", Perf.TASK, "task", {"aspects": job_aspects})
        bus.run()
        wall_ms = (time.perf_counter() - start) * 1000.0
        cpu_ms = (time.process_time() - cpu_start) * 1000.0
        if not coordinator.finished:
            raise RuntimeError("conversation went quiet before every job was decided (protocol bug)")
        report = self._report(board, bus, before, wall_ms, job_aspects)
        report.metrics["cpu_ms"] = round(cpu_ms, 1)  # process CPU time over all threads: cpu/wall ~ cores kept busy
        report.metrics["rss_mb"] = _rss_mb()
        return report

    def _report(self, board: Blackboard, bus: MessageBus, before: dict, wall_ms: float, order: list[str]) -> Report:
        regions = []
        for rid, region in board.regions.items():
            review = board.reviews[rid]
            decided = board.region_decisions(rid)
            attrs = {a: decision_dict(decided[a]) for a in order if a in decided and a != "caption"}
            flags = list(review.flags)
            if any(d.degraded for d in decided.values()):
                flags.append("latency budget: some aspects were decided with reduced effort (fewer experts and/or no debate)")
            regions.append(RegionReport(rid, region.label, region.bbox, review.caption, review.synthesized, attrs,
                                        flags, review.candidates))
        perf = Counter(m.perf.value for m in bus.transcript)
        decisions = [d for d in board.decisions.values() if d.aspect != "caption"]
        expert_stats = {}
        for e in self.experts:
            now, was = e.stats(), before[e.name]
            expert_stats[e.name] = {k: round(now[k] - was[k], 1) for k in now}
        metrics = {
            "messages_total": len(bus.transcript),
            "messages_by_type": dict(perf),
            "jobs": len(board.decisions),
            "jobs_with_debate": sum(1 for d in decisions if d.rounds > 0),
            "contested": sum(1 for d in decisions if d.contested),
            "degraded_jobs": sum(1 for d in board.decisions.values() if d.degraded),
            "escalations": sum(1 for m in bus.transcript if m.perf is Perf.REQUEST and m.content.get("escalate")),
            "stance_messages": sum(1 for m in bus.transcript if m.perf is Perf.STANCE),
            "conversions": sum(len(d.converted) for d in decisions),
            "expert_stats": expert_stats,
            "charged_ms_total": round(sum(s["charged_ms"] for s in expert_stats.values()), 1),
            "wall_ms": round(wall_ms, 1),
        }
        return Report(regions, metrics, list(bus.transcript), self.reliability.snapshot())
