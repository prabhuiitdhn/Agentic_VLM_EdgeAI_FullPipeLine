"""Planners decide the NEXT action from the current state (the 'brain' of the agent loop).

RulePlanner  - deterministic state machine. Default for tiny devices: zero model calls,
               fully explainable, fully testable.
LlmPlanner   - asks the language model to pick among the *legal* actions the rule planner
               proposes. The LLM can never invent a tool or arguments (constrained choice),
               so a small, flaky model cannot break the loop. If there is only one legal
               action it skips the model call entirely.
"""
from __future__ import annotations

import re

from edgevlm.agent.state import AgentState
from edgevlm.core.config import AgentConfig
from edgevlm.core.interfaces import Planner, VLM
from edgevlm.core.types import Action
from edgevlm.vlm.prompts import PromptBuilder


class RulePlanner(Planner):
    def __init__(self, config: AgentConfig, default_conf: float) -> None:
        self.cfg = config
        self.default_conf = default_conf

    def legal_actions(self, state: AgentState) -> list[Action]:
        cfg, task = self.cfg, state.task

        if not task.targets and task.unresolved:  # nothing the detector can name -> ask the VLM
            if not state.scene_described:
                return [Action("describe_scene", {}, f"detector has no label for {task.unresolved}; ask the VLM")]
            return [Action("finish", {}, "scene answered")]

        if state.detect_attempts == 0:
            return [Action("detect", {}, "first pass at the default confidence")]

        if not state.detections:
            options: list[Action] = []
            large = max(state.image.shape[:2]) > cfg.tile_size * 1.25
            if not state.lowered_conf and state.conf_threshold > cfg.retry_conf_floor:
                options.append(Action("detect", {"conf": cfg.retry_conf_floor}, "nothing found: lower the confidence"))
            elif not state.tiled_tried and large:
                options.append(Action("detect_tiled", {"conf": cfg.retry_conf_floor}, "still nothing: look for small objects"))
            if not state.scene_described:
                options.append(Action("describe_scene", {}, "detector found nothing: ask the VLM about the whole image"))
            options.append(Action("finish", {"reason": "nothing found"}, "give up gracefully"))
            return options

        if not state.selection_done:
            return [Action("select_objects", {}, "choose which detections deserve a VLM call")]

        pending = state.pending
        if pending and state.vlm_calls < cfg.max_vlm_calls:
            index = pending[0]
            label = state.selected[index].label
            return [Action("describe_object", {"index": index}, f"describe selected object {index} ({label})")]

        if task.unresolved and not state.scene_described:
            return [Action("describe_scene", {}, f"also ask the VLM about {task.unresolved}")]

        return [Action("finish", {}, "all selected objects handled")]

    def next_action(self, state: AgentState) -> Action:
        return self.legal_actions(state)[0]


class LlmPlanner(Planner):
    def __init__(self, rules: RulePlanner, vlm: VLM) -> None:
        self._rules, self._vlm = rules, vlm

    def next_action(self, state: AgentState) -> Action:
        options = self._rules.legal_actions(state)
        if len(options) == 1:
            return options[0]
        prompt = PromptBuilder.choice_prompt(state.summary_line(), [o.thought for o in options])
        reply = self._vlm.generate_text(prompt, max_new_tokens=4)
        match = re.search(r"\d+", reply)
        choice = int(match.group()) if match and int(match.group()) < len(options) else 0
        chosen = options[choice]
        return Action(chosen.tool, chosen.args, f"{chosen.thought} [llm chose {choice}]")
