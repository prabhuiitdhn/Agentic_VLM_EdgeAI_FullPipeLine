"""Claims (what an expert asserts), decisions (what the aggregator concludes) and the fusion maths.

`fuse` is a PURE function (no agents, no models): this is the heart of the mixture and is unit-tested on its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from mamoe.colors import color_similarity

ABSTAIN = ""  # an expert that cannot answer returns an empty value with confidence 0


@dataclass
class Claim:
    job: str                      # "<region_id>:<aspect>"
    region_id: int
    aspect: str
    expert: str
    value: str                    # canonical value ('' = abstain)
    confidence: float             # expert's own confidence in [0,1]
    raw: str = ""                 # what the expert actually said
    evidence: dict[str, Any] = field(default_factory=dict)
    charged_ms: float = 0.0       # latency charged to this claim (original latency even if memoised)
    kind: str = "answer"          # "answer" | "choice" (forced-choice during a debate)

    @property
    def abstained(self) -> bool:
        return self.value == ABSTAIN or self.confidence <= 0.0


@dataclass
class Decision:
    region_id: int
    aspect: str
    value: Optional[str]
    confidence: float
    agreement: float
    support: list[str] = field(default_factory=list)
    dissent: list[dict[str, Any]] = field(default_factory=list)
    abstained: list[str] = field(default_factory=list)
    rounds: int = 0               # debate rounds used (0 = consensus at first look)
    contested: bool = False
    degraded: bool = False        # decided under a latency budget with reduced effort (fewer experts / no debate)
    converted: list[str] = field(default_factory=list)  # agents that CHANGED THEIR MIND during the debate (conceded to the final value)
    candidates: list[dict[str, Any]] = field(default_factory=list)  # caption jobs: every candidate, undecided


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def similarity(aspect: str, a: str, b: str) -> float:
    if aspect == "color":
        return color_similarity(a, b)
    if a == b:
        return 1.0
    if aspect in ("position", "size"):
        return 0.0
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return 0.5 if len(ta & tb) / len(ta | tb) >= 0.5 else 0.0


@dataclass
class Fusion:
    value: Optional[str]
    agreement: float
    mean_confidence: float
    confidence: float
    support: list[str]
    dissent: list[dict[str, Any]]
    abstained: list[str]
    scores: dict[str, float]


def claim_weight(base_weight: float, confidence: float) -> float:
    """Gate weight x (0.5 + 0.5 x expert confidence): confidence modulates trust but never zeroes a trusted expert."""
    return base_weight * (0.5 + 0.5 * confidence)


def fuse(aspect: str, claims: Sequence[Claim], base_weights: dict[str, float]) -> Fusion:
    """Soft weighted vote.

    score(v) = sum_i w_i * sim(v, v_i)           (sim = 1 same, 0.5 neighbour, 0 otherwise)
    value    = argmax score;  agreement = score(value) / sum_i w_i
    """
    usable = [c for c in claims if not c.abstained]
    abstained = [c.expert for c in claims if c.abstained]
    if not usable:
        return Fusion(None, 0.0, 0.0, 0.0, [], [], abstained, {})
    weights = [claim_weight(base_weights.get(c.expert, 1.0), c.confidence) for c in usable]
    total = sum(weights)
    scores: dict[str, float] = {}
    for cand in dict.fromkeys(c.value for c in usable):
        scores[cand] = sum(w * similarity(aspect, cand, c.value) for w, c in zip(weights, usable))
    best_weight = {v: max(w for w, c in zip(weights, usable) if c.value == v) for v in scores}
    value = max(scores, key=lambda v: (round(scores[v], 9), best_weight[v]))
    agreement = scores[value] / total if total else 0.0
    mean_conf = sum(w * c.confidence for w, c in zip(weights, usable)) / total if total else 0.0
    support = [c.expert for c in usable if similarity(aspect, value, c.value) >= 0.5]
    dissent = [{"expert": c.expert, "value": c.value, "confidence": round(c.confidence, 3)}
               for c in usable if similarity(aspect, value, c.value) < 0.5]
    return Fusion(value, agreement, mean_conf, agreement * mean_conf, support, dissent, abstained,
                  {k: round(v, 4) for k, v in scores.items()})
