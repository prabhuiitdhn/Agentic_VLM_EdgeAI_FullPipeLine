"""Moderator (named `Aggregator` in the code): runs the DEBATE protocol. It does not judge; the debaters do.

What it does, and what it deliberately does NOT do
  * collects each agent's independent opening claim
  * if the claims already agree (and are confident) -> done, no debate (cheap path)
  * if they disagree -> opens the floor: it tells the debaters the candidate answers; THEY exchange STANCE messages directly,
    revise their own beliefs, and report HOLD or CONCEDE. The moderator only reads those positions.
  * consensus  = every debater prefers the same candidate after a round
  * no consensus after the allowed rounds -> (optionally) calls ONE extra agent as juror, who joins a final round
  * still split -> tie-break by pooling the debaters' own final beliefs; marked CONTESTED when the margin is thin
  * under a latency budget it skips the debate and says so (`degraded`)
Caption jobs are not debated: all candidates go to the Critic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from mamoe.beliefs import geometric_pool, normalize_belief, preferred
from mamoe.bus import Agent
from mamoe.budget import Deadline
from mamoe.claims import Claim, Decision, Fusion, fuse, similarity
from mamoe.config import AggregationConfig
from mamoe.messages import Message, Perf


@dataclass
class _JobState:
    region_id: int
    aspect: str
    expected: set[str] = field(default_factory=set)
    weights: dict[str, float] = field(default_factory=dict)
    claims: dict[str, Claim] = field(default_factory=dict)
    phase: str = "collect"          # collect | debating | escalating | done
    round: int = 0
    debaters: list[str] = field(default_factory=list)
    positions: dict[str, dict[str, Any]] = field(default_factory=dict)
    candidates: list[str] = field(default_factory=list)
    escalated: bool = False
    degraded: bool = False
    last_positions: dict[str, dict[str, Any]] = field(default_factory=dict)


class Aggregator(Agent):
    def __init__(self, name: str, cfg: AggregationConfig, router: str = "router", coordinator: str = "coordinator",
                 deadline: Optional[Deadline] = None) -> None:
        super().__init__(name)
        self.cfg, self.router, self.coordinator, self.deadline = cfg, router, coordinator, deadline
        self.jobs: dict[str, _JobState] = {}

    # ---- message handling --------------------------------------------------------------------------------
    def handle(self, msg: Message) -> None:
        c = msg.content
        if msg.perf is Perf.EXPECT:
            self._on_expect(msg)
        elif msg.perf is Perf.INFORM and msg.topic == "claim":
            st = self.jobs[c["job"]]
            st.claims[c["claim"].expert] = c["claim"]
            if st.phase in ("collect", "escalating") and st.expected <= set(st.claims):
                self._evaluate(c["job"], msg)
        elif msg.perf is Perf.INFORM and msg.topic == "no_escalation":
            st = self.jobs[c["job"]]
            if st.phase == "escalating":
                st.phase = "collect"
                st.escalated = True
                self._finish_after_stalemate(c["job"], msg) if st.round > 0 else self._finish_vote(c["job"], self._fusion(st), msg)
        elif msg.perf is Perf.POSITION:
            st = self.jobs[c["job"]]
            if st.phase == "debating" and c["round"] == st.round:
                st.positions[c["expert"]] = c
                if set(st.debaters) <= set(st.positions):
                    self._end_round(c["job"], msg)

    def _on_expect(self, msg: Message) -> None:
        c = msg.content
        st = self.jobs.get(c["job"])
        if st is None:
            st = self.jobs[c["job"]] = _JobState(c["region_id"], c["aspect"])
        st.expected |= set(c["experts"])
        st.weights.update(c["weights"])
        st.degraded = st.degraded or bool(c.get("degraded"))
        if st.phase != "escalating":
            st.phase = "collect"
        if not st.expected:  # nobody competent / affordable for this aspect
            st.degraded = True
            self._finish_vote(c["job"], fuse(st.aspect, [], {}), msg)

    # ---- decision logic ----------------------------------------------------------------------------------
    def _fusion(self, st: _JobState) -> Fusion:
        return fuse(st.aspect, list(st.claims.values()), st.weights)

    def _accepted(self, f: Fusion) -> bool:
        return f.value is not None and f.agreement >= self.cfg.accept_agreement and f.mean_confidence >= self.cfg.min_confidence

    def _out_of_time(self) -> bool:
        return self.deadline is not None and self.deadline.limited and self.deadline.remaining_ms() < self.cfg.min_debate_budget_ms

    def _evaluate(self, job: str, cause: Message) -> None:
        st = self.jobs[job]
        usable = [c for c in st.claims.values() if not c.abstained]
        f = self._fusion(st)
        if st.aspect == "caption":
            self._finish_vote(job, f, cause)
        elif st.escalated and st.round > 0:           # a juror just arrived after a stalemate: one final round, all agents
            self._open_floor(job, st.round + 1, cause)
        elif self._accepted(f) and len(usable) >= 1:   # opening claims already agree (or a single confident expert)
            self._finish_vote(job, f, cause)
        elif len(usable) >= 2 and self.cfg.max_debate_rounds > 0:
            if self._out_of_time():
                st.degraded = True
                self._finish_vote(job, f, cause)
            else:
                self._open_floor(job, 1, cause)
        elif self.cfg.max_debate_rounds > 0 and not st.escalated and not self._out_of_time():
            st.phase, st.escalated = "escalating", True      # too few opinions to debate: bring in a peer
            self.send(self.router, Perf.REQUEST, "route", {"job": job, "region_id": st.region_id, "aspect": st.aspect,
                                                           "escalate": True, "exclude": sorted(st.expected)}, reply_to=cause.id)
        else:
            st.degraded = st.degraded or self._out_of_time()
            self._finish_vote(job, f, cause)

    # ---- the debate --------------------------------------------------------------------------------------
    def _open_floor(self, job: str, round_no: int, cause: Message) -> None:
        st = self.jobs[job]
        f = self._fusion(st)
        st.candidates = [v for v in sorted(f.scores, key=lambda v: -f.scores[v])][:3]
        st.debaters = [e for e, cl in st.claims.items() if not cl.abstained]
        st.round, st.phase, st.positions = round_no, "debating", {}
        for expert in st.debaters:
            self.send(expert, Perf.DEBATE, "debate", {
                "job": job, "region_id": st.region_id, "aspect": st.aspect, "round": round_no, "candidates": st.candidates,
                "peers": [e for e in st.debaters if e != expert], "weights": {e: st.weights.get(e, 1.0) for e in st.debaters},
                "stubbornness": self.cfg.stubbornness}, reply_to=cause.id)

    def _end_round(self, job: str, cause: Message) -> None:
        st = self.jobs[job]
        st.last_positions = dict(st.positions)
        prefs = {e: p["preferred"] for e, p in st.positions.items()}
        if len(set(prefs.values())) == 1:
            self._finish_debate(job, consensus=True, cause=cause)
        elif st.round < self.cfg.max_debate_rounds and not self._out_of_time():
            self._open_floor(job, st.round + 1, cause)
        else:
            self._finish_after_stalemate(job, cause)

    def _finish_after_stalemate(self, job: str, cause: Message) -> None:
        st = self.jobs[job]
        if self.cfg.escalate_on_stalemate and not st.escalated and not self._out_of_time():
            st.phase, st.escalated = "escalating", True
            self.send(self.router, Perf.REQUEST, "route", {"job": job, "region_id": st.region_id, "aspect": st.aspect, "escalate": True,
                                                           "exclude": sorted(st.expected)}, reply_to=cause.id)
        else:
            st.degraded = st.degraded or self._out_of_time()
            self._finish_debate(job, consensus=False, cause=cause)

    def _finish_debate(self, job: str, consensus: bool, cause: Message) -> None:
        st = self.jobs[job]
        pos = st.last_positions or st.positions
        trust = {e: max(st.weights.get(e, 1.0), 1e-9) for e in pos}
        total = sum(trust.values())
        pooled = geometric_pool({e: normalize_belief(p["belief"], st.candidates) for e, p in pos.items()},
                                {e: trust[e] / total for e in pos}, st.candidates)
        value = preferred(pooled) if not consensus else next(iter({p["preferred"] for p in pos.values()}))
        ranked = sorted(pooled.values(), reverse=True)
        margin = ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0)
        support = [e for e, p in pos.items() if p["preferred"] == value]
        dissent = [{"expert": e, "value": p["preferred"], "confidence": round(max(p["belief"].values()), 3)}
                   for e, p in pos.items() if p["preferred"] != value]
        converted = [e for e, p in pos.items() if p["stance"] == "CONCEDE" and p["preferred"] == value]
        contested = (not consensus) and margin < 0.25
        decision = Decision(st.region_id, st.aspect, value, round(pooled[value], 4), round(len(support) / len(pos), 4), support, dissent,
                            [c.expert for c in st.claims.values() if c.abstained], st.round, contested, st.degraded, converted)
        self._publish(job, decision, value, cause)

    def _finish_vote(self, job: str, f: Fusion, cause: Message) -> None:
        st = self.jobs[job]
        if st.aspect == "caption":
            cands = [{"expert": c.expert, "value": c.value, "confidence": round(c.confidence, 3)} for c in st.claims.values()]
            decision = Decision(st.region_id, st.aspect, None, 0.0, 1.0, abstained=f.abstained, candidates=cands, degraded=st.degraded)
            self._publish(job, decision, None, cause)
            return
        decision = Decision(st.region_id, st.aspect, f.value, round(f.confidence, 4), round(f.agreement, 4), f.support, f.dissent,
                            f.abstained, st.round, False, st.degraded)
        self._publish(job, decision, f.value, cause)

    def _publish(self, job: str, decision: Decision, value: Optional[str], cause: Message) -> None:
        st = self.jobs[job]
        st.phase = "done"
        if st.aspect != "caption" and value is not None:
            obs = [(c.expert, st.aspect, similarity(st.aspect, value, c.value)) for c in st.claims.values() if not c.abstained]
            if obs:
                self.send(self.router, Perf.FEEDBACK, "feedback", {"job": job, "observations": obs}, reply_to=cause.id)
        self.send(self.coordinator, Perf.DECISION, "decision", {"job": job, "decision": decision}, reply_to=cause.id)
