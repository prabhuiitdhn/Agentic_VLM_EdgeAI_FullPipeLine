"""Router = the GATE of the mixture, implemented as a Contract-Net manager.

For every job (region, aspect) it broadcasts a CFP, collects BIDs (competence + estimated cost) and AWARDs the job to a
sparse subset of experts. Experts that are not awarded do NO computation: that is the compute saving of sparse MoE.

    gate score = trusted_competence / (1 + cost_lambda * cost_seconds)
    trusted_competence = declared competence x reliability  (reliability is learned online from agreement with decisions)

Modes: "dense" = every competent expert (a plain ensemble, the baseline) · "topk" = best k (sparse MoE) ·
"single:<name>" = one fixed expert (ablation).

Honest note on learning: real MoE gates are trained by gradient descent with a load-balancing loss. This gate is a
bandit-style online estimate (Beta-like) and uses AGREEMENT as a proxy for correctness, which can reinforce a popular
mistake. See docs/01_concepts.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from mamoe.bus import Agent
from mamoe.budget import CHEAP_MS, Deadline
from mamoe.config import RoutingConfig
from mamoe.messages import Message, Perf


class Reliability:
    """reliability(expert, aspect) = (prior*strength + agreements) / (strength + observations), prior = declared competence."""

    def __init__(self, strength: float = 4.0) -> None:
        self.strength = strength
        self.stats: dict[tuple[str, str], list[float]] = {}

    def factor(self, expert: str, aspect: str, prior: float) -> float:
        agree, n = self.stats.get((expert, aspect), [0.0, 0.0])
        return (prior * self.strength + agree) / (self.strength + n) if (self.strength + n) > 0 else prior

    def update(self, expert: str, aspect: str, agreement: float) -> None:
        s = self.stats.setdefault((expert, aspect), [0.0, 0.0])
        s[0] += agreement
        s[1] += 1.0

    def snapshot(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for (expert, aspect), (agree, n) in sorted(self.stats.items()):
            out.setdefault(expert, {})[aspect] = {"agreement_rate": round(agree / n, 3) if n else None, "n": int(n)}
        return out


@dataclass
class _Job:
    region_id: int
    aspect: str
    bids: dict[str, dict[str, Any]] = field(default_factory=dict)
    awarded: list[str] = field(default_factory=list)


class Router(Agent):
    def __init__(self, name: str, cfg: RoutingConfig, expert_names: list[str], reliability: Reliability,
                 aggregator: str = "aggregator", deadline: Optional[Deadline] = None) -> None:
        super().__init__(name)
        self.cfg, self.expert_names, self.reliability, self.aggregator = cfg, expert_names, reliability, aggregator
        self.deadline = deadline
        self.jobs: dict[str, _Job] = {}

    def handle(self, msg: Message) -> None:
        c = msg.content
        if msg.perf is Perf.REQUEST and msg.topic == "route":
            job = c["job"]
            if c.get("escalate"):
                self._escalate(job, set(c.get("exclude", [])), msg)
            else:
                self.jobs[job] = _Job(c["region_id"], c["aspect"])
                self.send("@experts", Perf.CFP, "cfp", {"job": job, "region_id": c["region_id"], "aspect": c["aspect"]}, reply_to=msg.id)
        elif msg.perf is Perf.BID:
            job = self.jobs[c["job"]]
            job.bids[c["expert"]] = c
            if len(job.bids) == len(self.expert_names):
                self._award_initial(c["job"], msg)
        elif msg.perf is Perf.FEEDBACK:
            for expert, aspect, agreement in c["observations"]:
                self.reliability.update(expert, aspect, agreement)

    # ---- gating -------------------------------------------------------------------------------------------
    def _ranked(self, job: _Job, exclude: set[str]) -> list[tuple[str, float, float]]:
        """[(expert, trusted_competence, gate_score)] best first, only experts that bid competence > 0."""
        rows = []
        for name in self.expert_names:  # registration order = deterministic tie-break
            bid = job.bids.get(name)
            if bid is None or name in exclude or bid["competence"] <= 0:
                continue
            trusted = self.reliability.factor(name, job.aspect, bid["competence"])
            score = trusted / (1.0 + self.cfg.cost_lambda * bid["cost_ms"] / 1000.0)
            rows.append((name, trusted, score))
        return sorted(rows, key=lambda r: -r[2])

    def _pick(self, ranked: list[tuple[str, float, float]], job: _Job) -> tuple[list[tuple[str, float, float]], bool]:
        """Choose who works. Returns (chosen, degraded). Under a latency budget an expert is only awarded if its estimated cost
        still fits (cheap classical experts always fit), so the system degrades instead of overrunning."""
        mode = self.cfg.mode
        if mode.startswith("single:"):
            want = mode.split(":", 1)[1]
            candidates = [r for r in ranked if r[0] == want][:1] or ranked[:1]
            target = 1
        else:
            candidates = ranked
            target = len(ranked) if mode == "dense" else self.cfg.k
        limited = self.deadline is not None and self.deadline.limited
        remaining = self.deadline.remaining_ms() if limited else float("inf")
        chosen, spent, skipped = [], 0.0, False
        for row in candidates:
            if len(chosen) >= target:
                break
            cost = job.bids[row[0]]["cost_ms"]
            if cost <= CHEAP_MS or spent + cost <= remaining:
                chosen.append(row)
                spent += cost
            else:
                skipped = True
        return chosen, skipped and len(chosen) < target

    def _award_initial(self, job_id: str, cause: Message) -> None:
        job = self.jobs[job_id]
        chosen, degraded = self._pick(self._ranked(job, set()), job)
        weights = {name: round(trusted, 4) for name, trusted, _ in chosen}
        job.awarded = [name for name, _, _ in chosen]
        self.send(self.aggregator, Perf.EXPECT, "expect", {"job": job_id, "region_id": job.region_id, "aspect": job.aspect,
                                                           "experts": job.awarded, "weights": weights, "degraded": degraded}, reply_to=cause.id)
        for name in job.awarded:
            self.send(name, Perf.AWARD, "award", {"job": job_id, "region_id": job.region_id, "aspect": job.aspect}, reply_to=cause.id)

    def _escalate(self, job_id: str, exclude: set[str], cause: Message) -> None:
        """Bring in the next best expert that has not spoken yet (a peer for a lone expert, or a juror after a stalemate)."""
        job = self.jobs[job_id]
        ranked = [] if self.cfg.mode.startswith("single:") else self._ranked(job, exclude | set(job.awarded))
        if ranked and self.deadline is not None and self.deadline.limited:
            cost = job.bids[ranked[0][0]]["cost_ms"]
            if cost > CHEAP_MS and cost > self.deadline.remaining_ms():
                ranked = []  # cannot afford the next expert: tell the moderator
        if not ranked:
            self.send(self.aggregator, Perf.INFORM, "no_escalation", {"job": job_id}, reply_to=cause.id)
            return
        name, trusted, _ = ranked[0]
        job.awarded.append(name)
        self.send(self.aggregator, Perf.EXPECT, "expect", {"job": job_id, "region_id": job.region_id, "aspect": job.aspect,
                                                           "experts": [name], "weights": {name: round(trusted, 4)}, "extend": True},
                  reply_to=cause.id)
        self.send(name, Perf.AWARD, "award", {"job": job_id, "region_id": job.region_id, "aspect": job.aspect, "escalation": True},
                  reply_to=cause.id)
