"""Severity-aware decision policy: how much of the pipeline a detection may use, given how severe it is and how long you can wait.

Why it exists: on this design the VLM is slow (vision ~1 s class + ~80 single-token decoder runs for the prompt) while a detector answers in
tens of milliseconds. A critical event must not wait for a language model. So:
    CRITICAL  -> act on the detector result NOW; the VLM (if any) only confirms later
    HIGH      -> short, token-capped VLM answer inside a tight budget (act_now: the action does not wait for it)
    MEDIUM    -> medium answer inside a few seconds
    LOW       -> full description, can be deferred
The planner estimates the VLM cost from a latency model (placeholders until measured on the board; updated from every real run) and chooses
the largest token budget that still fits; if even `min_vlm_tokens` do not fit, it falls back to the detector-only decision and says why.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from amba_vlm.config import AmbaConfig, LatencyPrior, SeverityRule

LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


@dataclass
class Plan:
    severity: str
    action: str                 # detector_only | vlm | defer
    max_new_tokens: int
    question: str
    budget_ms: float
    est_ms: float               # estimated VLM time (0 for detector_only / defer)
    act_now: bool               # the downstream action must NOT wait for the VLM
    reason: str


class LatencyModel:
    """vision + prompt prefill (one decoder run per prompt token, embed for the non-image ones) + decode (embed + decoder per token)."""

    def __init__(self, prior: LatencyPrior, prompt_tokens: int = 81, image_tokens: int = 64) -> None:
        self.vision_ms, self.step_ms, self.embed_ms, self.alpha = prior.vision_ms, prior.decoder_step_ms, prior.embed_ms, prior.ema
        self.prompt_tokens, self.image_tokens = prompt_tokens, image_tokens

    def prefill_ms(self) -> float:
        return self.prompt_tokens * self.step_ms + (self.prompt_tokens - self.image_tokens) * self.embed_ms

    def estimate(self, new_tokens: int) -> float:
        return self.vision_ms + self.prefill_ms() + max(new_tokens - 1, 0) * (self.step_ms + self.embed_ms)

    def max_tokens_within(self, budget_ms: float) -> int:
        spare = budget_ms - self.vision_ms - self.prefill_ms()
        return 0 if spare < 0 else 1 + int(spare // (self.step_ms + self.embed_ms))

    def update(self, stats: dict) -> None:
        """Learn from a real run (VLMAmbaFwk.stats): exponential moving average of the three costs."""
        a = self.alpha
        if "vision_ms" in stats:
            self.vision_ms = (1 - a) * self.vision_ms + a * stats["vision_ms"]
        n_prompt = stats.get("prompt_tokens")
        if n_prompt and "prefill_ms" in stats:
            self.prompt_tokens = int(n_prompt)
            per = (stats["prefill_ms"] - (n_prompt - self.image_tokens) * self.embed_ms) / n_prompt
            self.step_ms = (1 - a) * self.step_ms + a * max(per, 0.1)


class SeverityPlanner:
    def __init__(self, cfg: AmbaConfig, latency: Optional[LatencyModel] = None) -> None:
        self.cfg = cfg.severity
        self.latency = latency or LatencyModel(self.cfg.latency, image_tokens=cfg.geometry.image_tokens)

    def classify(self, detections: Iterable[tuple[str, float]]) -> str:
        """Highest severity among detections that pass min_score. Input: (label, score) pairs."""
        best = self.cfg.default_severity
        for label, score in detections:
            if score < self.cfg.min_score:
                continue
            sev = self.cfg.class_severity.get(label, self.cfg.default_severity)
            if LEVELS.index(sev) > LEVELS.index(best):
                best = sev
        return best

    def plan(self, severity: str, budget_ms: Optional[float] = None) -> Plan:
        rule: SeverityRule = self.cfg.levels[severity]
        budget = rule.latency_budget_ms if budget_ms is None else budget_ms
        if rule.action == "defer":
            return Plan(severity, "defer", 0, "", budget, 0.0, rule.act_now, "deferred by policy: run when idle / charging")
        if rule.action == "detector_only":
            return Plan(severity, "detector_only", 0, "", budget, 0.0, True, "policy: decide on the detector, never wait for the VLM")
        fit = self.latency.max_tokens_within(budget)
        n = min(rule.max_new_tokens, fit)
        if n < self.cfg.min_vlm_tokens:
            return Plan(severity, "detector_only", 0, "", budget, 0.0, True,
                        f"budget {budget:.0f} ms fits only {fit} token(s) (vision {self.latency.vision_ms:.0f} + prefill {self.latency.prefill_ms():.0f} ms): "
                        f"decide on the detector, optionally run the VLM later")
        return Plan(severity, "vlm", n, rule.question, budget, self.latency.estimate(n), rule.act_now,
                    f"{n} tokens fit the {budget:.0f} ms budget (estimate {self.latency.estimate(n):.0f} ms)")
