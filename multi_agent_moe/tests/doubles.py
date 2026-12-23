"""Test doubles: scripted agents so the DEBATE PROTOCOL (routing, peer stances, revision, juror, deadline) is tested without any model."""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from mamoe.beliefs import normalize_belief
from mamoe.blackboard import Region
from mamoe.claims import Claim
from mamoe.config import SystemConfig, load_config
from mamoe.experts.base import Expert


class ScriptedExpert(Expert):
    """An agent with a fixed opening answer and fixed 'knowledge': how plausible it finds each candidate value.

    `knowledge` is its first-impression belief; `second_look` replaces it when the debate reaches round 2 (new evidence)."""

    kind = "scripted"

    def __init__(self, name: str, answers: dict[str, tuple[str, float]], competence: dict[str, float], cost_ms: float = 100.0,
                 knowledge: Optional[dict[str, float]] = None, second_look: Optional[dict[str, float]] = None, delay: float = 0.0) -> None:
        super().__init__(name)
        self.answers, self.comp, self.cost = answers, competence, cost_ms
        self.knowledge, self.looks_knowledge = knowledge or {}, second_look
        self.delay = delay  # real seconds of simulated work per answer (for real-time tests)
        self.assess_calls: list[int] = []

    def competence(self, aspect: str) -> float:
        return self.comp.get(aspect, 0.0)

    def prior_cost_ms(self, aspect: str) -> float:
        return self.cost

    def answer(self, region: Region, aspect: str) -> Claim:
        if self.delay:
            time.sleep(self.delay)
        self.real_calls += 1
        value, conf = self.answers[aspect]
        return Claim(f"{region.id}:{aspect}", region.id, aspect, self.name, value, conf, raw=value, charged_ms=self.cost)

    def assess(self, region: Region, aspect: str, options: list[str], look: int):
        self.assess_calls.append(look)
        know = self.looks_knowledge if (look >= 2 and self.looks_knowledge is not None) else self.knowledge
        belief = normalize_belief({o: know.get(o, 0.1) for o in options}, options)
        return belief, f"I know {know}", 0.0


def cfg(**routing) -> SystemConfig:
    return load_config(None, {"routing": routing} if routing else None)


def scene(n_regions: int = 1):
    image = np.full((100, 100, 3), 128, dtype=np.uint8)
    regions = [Region(i + 1, "car", (10.0 + i, 10.0, 60.0 + i, 60.0)) for i in range(n_regions)]
    return image, regions


def agent(name: str, value: str, knowledge: Optional[dict[str, float]] = None, conf: float = 0.9, comp: float = 0.7, cost: float = 100.0,
          caption: str = "A car on the road", second_look: Optional[dict[str, float]] = None, delay: float = 0.0) -> ScriptedExpert:
    """A colour-and-caption agent that opens with `value` and judges candidates by `knowledge`."""
    return ScriptedExpert(name, {"color": (value, conf), "caption": (caption, 0.8)}, {"color": comp, "caption": comp}, cost,
                          knowledge if knowledge is not None else {value: 0.8}, second_look, delay)
