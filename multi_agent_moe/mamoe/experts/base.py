"""Expert = an independent AGENT with its own knowledge. It can bid, answer, and DEBATE its peers directly.

Life cycle of one job:
  CFP  -> BID                      (contract net: "can you do this, how well, how costly?")
  AWARD -> answers from ITS OWN knowledge, sends the opening claim to the moderator (it has NOT seen anyone else's answer)
  DEBATE (from moderator) -> assess the candidate answers with ITS OWN knowledge -> send STANCE directly to every peer
  STANCE (from peers)     -> revise its belief (belief.revise) -> tell the moderator its POSITION: HOLD or CONCEDE

The expert decides to agree or disagree by judging the peer's answer with its own knowledge (assess), not by obeying a referee.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from mamoe.beliefs import combine_looks, normalize_belief, preferred, revise, uniform_belief
from mamoe.blackboard import Blackboard, Region
from mamoe.bus import Agent
from mamoe.claims import Claim
from mamoe.messages import Message, Perf


@dataclass
class _Debate:
    own_value: str
    candidates: list[str] = field(default_factory=list)
    peers: list[str] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)
    stubbornness: float = 0.5
    round: int = 0
    belief: Optional[dict[str, float]] = None
    ready: bool = False                      # my own assessment for the current round is done
    ms: float = 0.0                          # assessment cost of the current round
    reason: str = ""
    stances: dict[tuple[int, str], dict] = field(default_factory=dict)  # (round, peer) -> stance content


class Expert(Agent):
    groups = frozenset({"experts"})
    kind = "expert"

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.board: Optional[Blackboard] = None
        self.real_calls = 0          # actual model invocations (answers + assessments)
        self.memo_hits = 0           # served from the memo (free, but still charged for cost accounting)
        self.assessments = 0         # how many times this agent judged a candidate list (debate work)
        self.charged_ms = 0.0
        self.router_name = "router"
        self.aggregator_name = "aggregator"
        self._cost_history: dict[str, list[float]] = {}
        self._own: dict[str, Claim] = {}
        self._debates: dict[str, _Debate] = {}

    # ---- to implement ------------------------------------------------------------------------------------
    def competence(self, aspect: str) -> float:
        raise NotImplementedError

    def competence_for(self, region: Region, aspect: str) -> tuple[float, str]:
        """INPUT-CONDITIONED competence (what a real MoE gate does): may look at the region/image. Returns (competence, note)."""
        return self.competence(aspect), ""

    def prior_cost_ms(self, aspect: str) -> float:
        raise NotImplementedError

    def answer(self, region: Region, aspect: str) -> Claim:
        raise NotImplementedError

    def assess(self, region: Region, aspect: str, options: list[str], look: int) -> tuple[dict[str, float], str, float]:
        """Judge every candidate with MY OWN knowledge. Returns (belief over options, one-line reason, cost in ms).
        `look` = 1 first impression, 2 = a second look that must gather NEW evidence. Default: no independent opinion."""
        return uniform_belief(options), "no independent evidence for this aspect", 0.0

    # ---- shared ------------------------------------------------------------------------------------------
    def est_cost_ms(self, aspect: str) -> float:
        hist = self._cost_history.get(aspect)
        return sum(hist[-5:]) / len(hist[-5:]) if hist else self.prior_cost_ms(aspect)

    def stats(self) -> dict[str, float]:
        return {"real_calls": self.real_calls, "memo_hits": self.memo_hits, "assessments": self.assessments,
                "charged_ms": round(self.charged_ms, 1)}

    def handle(self, msg: Message) -> None:
        c = msg.content
        if msg.perf is Perf.CFP:
            comp, note = self.competence_for(self.board.regions[c["region_id"]], c["aspect"])
            self.send(msg.sender, Perf.BID, "bid", {"job": c["job"], "expert": self.name, "competence": comp, "note": note,
                                                    "cost_ms": round(self.est_cost_ms(c["aspect"]), 1)}, reply_to=msg.id)
        elif msg.perf is Perf.AWARD:
            claim = self.answer(self.board.regions[c["region_id"]], c["aspect"])
            self.charged_ms += claim.charged_ms
            self._cost_history.setdefault(c["aspect"], []).append(claim.charged_ms)
            self.board.claims.append(claim)
            self._own[c["job"]] = claim
            self.send(self.aggregator_name, Perf.INFORM, "claim", {"job": c["job"], "claim": claim}, reply_to=msg.id)
        elif msg.perf is Perf.DEBATE:
            self._on_debate(msg)
        elif msg.perf is Perf.STANCE:
            st = self._debates.setdefault(c["job"], _Debate(own_value=""))
            st.stances[(c["round"], c["expert"])] = c
            self._try_close(c["job"], msg)

    # ---- the debate --------------------------------------------------------------------------------------
    def _on_debate(self, msg: Message) -> None:
        c = msg.content
        job = c["job"]
        own = self._own.get(job)
        st = self._debates.setdefault(job, _Debate(own_value=own.value if own else ""))
        if not st.own_value and own:
            st.own_value = own.value
        st.candidates, st.peers, st.weights = list(c["candidates"]), list(c["peers"]), dict(c["weights"])
        st.stubbornness, st.round = c["stubbornness"], c["round"]
        region = self.board.regions[c["region_id"]]
        look = 1 + (st.round - 1) % 2
        fresh, st.reason, st.ms = self.assess(region, c["aspect"], st.candidates, look)
        fresh = normalize_belief(fresh, st.candidates)
        st.belief = fresh if st.belief is None else combine_looks(normalize_belief(st.belief, st.candidates), fresh, st.candidates)
        self.charged_ms += st.ms
        self.assessments += 1
        st.ready = True
        for peer in st.peers:  # PEER-TO-PEER: tell every other debater how I weigh the candidates, and why
            self.send(peer, Perf.STANCE, "stance", {"job": job, "round": st.round, "expert": self.name, "belief": dict(st.belief),
                                                    "preferred": preferred(st.belief), "reason": st.reason}, reply_to=msg.id)
        self._try_close(job, msg)

    def _try_close(self, job: str, cause: Message) -> None:
        st = self._debates[job]
        if not st.ready or not all((st.round, p) in st.stances for p in st.peers):
            return
        beliefs = {self.name: st.belief, **{p: normalize_belief(st.stances[(st.round, p)]["belief"], st.candidates) for p in st.peers}}
        st.belief = revise(self.name, beliefs, {**st.weights, self.name: st.weights.get(self.name, 1.0)}, st.stubbornness, st.candidates)
        pref = preferred(st.belief)
        stance = "HOLD" if pref == st.own_value else "CONCEDE"
        st.ready = False
        self.send(self.aggregator_name, Perf.POSITION, "position", {
            "job": job, "round": st.round, "expert": self.name, "preferred": pref, "belief": dict(st.belief), "stance": stance,
            "own_claim": st.own_value, "reason": st.reason, "ms": st.ms}, reply_to=cause.id)
