"""Composition root: the ONLY place that knows which concrete classes are wired together.

Everything else depends on abstractions (core/interfaces.py). Swapping the detector or VLM
is a config change, not a code change.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from edgevlm.agent.agent import PerceptionAgent
from edgevlm.agent.goal import LlmGoalParser, RuleGoalParser
from edgevlm.agent.memory import ObjectMemory
from edgevlm.agent.planner import LlmPlanner, RulePlanner
from edgevlm.agent.policy import TopKAreaPolicy
from edgevlm.agent.tools import ToolContext
from edgevlm.agent.tracker import IouTracker
from edgevlm.core.config import AppConfig
from edgevlm.core.interfaces import Detector, VLM
from edgevlm.core.registry import DETECTORS, VLMS
from edgevlm.detection.label_resolver import LabelResolver
from edgevlm.runtime.profiler import Profiler

# Importing these modules registers their backends in the registries.
from edgevlm.detection import cpp_cli, yolo_onnx  # noqa: F401
from edgevlm.vlm import smolvlm_onnx  # noqa: F401


@dataclass
class App:
    agent: PerceptionAgent
    detector: Detector
    vlm: VLM
    profiler: Profiler
    config: AppConfig

    def close(self) -> None:
        self.detector.close()
        self.vlm.close()

    def __enter__(self) -> "App":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def build_app(
    config: AppConfig,
    detector: Optional[Detector] = None,
    vlm: Optional[VLM] = None,
    profiler: Optional[Profiler] = None,
    use_llm_goal_parser: bool = False,
) -> App:
    """Build the full object graph. Pass `detector`/`vlm` to inject test doubles."""
    profiler = profiler or Profiler()
    detector = detector or DETECTORS.create(config.detector.backend, config=config, profiler=profiler)
    vlm = vlm or VLMS.create(config.vlm.backend, config=config, profiler=profiler)

    ctx = ToolContext(
        config=config,
        detector=detector,
        vlm=vlm,
        memory=ObjectMemory(config.cache),
        tracker=IouTracker(),
        policy=TopKAreaPolicy(config.agent.top_k, config.agent.min_box_area_px),
        profiler=profiler,
    )
    rules = RulePlanner(config.agent, config.detector.conf_threshold)
    planner = LlmPlanner(rules, vlm) if config.agent.planner == "llm" else rules
    goal_parser = RuleGoalParser(LabelResolver(detector.labels))
    if use_llm_goal_parser:
        goal_parser = LlmGoalParser(vlm, goal_parser, list(detector.labels))
    return App(PerceptionAgent(ctx, planner, goal_parser), detector, vlm, profiler, config)
