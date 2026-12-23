"""Belief revision between debating agents (pure maths, no agents, no models).

Each agent holds a BELIEF: a probability distribution over the candidate answers (e.g. {"red": .7, "blue": .3}),
produced from its OWN knowledge. When agents exchange beliefs they REVISE:

    b_i'(v)  ∝  Π_j  b_j(v) ^ e_ij          (log-opinion pool; the exponents e_ij sum to 1)
    e_ii = σ + (1-σ)·w_i      e_ij = (1-σ)·w_j        w = normalised trust of each agent

σ is STUBBORNNESS: σ = 1 -> never listens, σ = 0 -> adopts the trust-weighted pool at once. With 0 < σ < 1 agents move
towards each other without necessarily agreeing in one step: this is the DeGroot / Friedkin-Johnsen opinion-dynamics family.
Geometric pooling is used because it treats each belief as independent evidence (a confident "no" from one agent can veto).
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

FLOOR = 0.02  # no agent is ever 100% sure: avoids log(0) and keeps every candidate revisable


def normalize_belief(raw: Mapping[str, float], keys: Sequence[str], floor: float = FLOOR) -> dict[str, float]:
    vals = {k: max(float(raw.get(k, 0.0)), 0.0) + floor for k in keys}
    s = sum(vals.values())
    return {k: v / s for k, v in vals.items()}


def uniform_belief(keys: Sequence[str]) -> dict[str, float]:
    return {k: 1.0 / len(keys) for k in keys}


def preferred(belief: Mapping[str, float]) -> str:
    """Most probable candidate; ties go to the earliest candidate (deterministic)."""
    return max(belief, key=lambda k: belief[k])


def geometric_pool(beliefs: Mapping[str, Mapping[str, float]], exponents: Mapping[str, float], keys: Sequence[str]) -> dict[str, float]:
    logp = {k: sum(exponents[a] * math.log(max(beliefs[a].get(k, FLOOR), 1e-9)) for a in beliefs) for k in keys}
    m = max(logp.values())
    exp = {k: math.exp(v - m) for k, v in logp.items()}
    z = sum(exp.values())
    return {k: v / z for k, v in exp.items()}


def revise(me: str, beliefs: Mapping[str, Mapping[str, float]], trust: Mapping[str, float], stubbornness: float,
           keys: Sequence[str]) -> dict[str, float]:
    """My belief after hearing everyone (including myself) in `beliefs`."""
    total = sum(max(trust.get(a, 1.0), 1e-9) for a in beliefs)
    share = {a: max(trust.get(a, 1.0), 1e-9) / total for a in beliefs}
    exps = {a: (1.0 - stubbornness) * share[a] for a in beliefs}
    exps[me] += stubbornness
    return geometric_pool(beliefs, exps, keys)


def combine_looks(old: Mapping[str, float], new: Mapping[str, float], keys: Sequence[str]) -> dict[str, float]:
    """Second look: merge earlier belief with fresh evidence (equal-weight geometric mean)."""
    return geometric_pool({"old": old, "new": new}, {"old": 0.5, "new": 0.5}, keys)
