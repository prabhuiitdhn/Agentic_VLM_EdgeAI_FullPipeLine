"""PerceptionAgent: the plan -> act -> observe loop with hard safety limits.

Guard rails (each is an interview talking point):
  * max_steps            - the loop can never run forever
  * time_budget_ms       - optional wall-clock cap per frame
  * max_vlm_calls        - the VLM is the expensive part; budget it explicitly
  * unknown tool / bad args -> becomes a failed Observation, never a crash
  * identical action repeated 3x -> forced finish (protects against a planner loop)
"""
from __future__ import annotations

import time
from typing import Optional

from edgevlm.agent.state import AgentState
from edgevlm.agent.tools import ToolContext, build_tools
from edgevlm.core.errors import EdgeVlmError
from edgevlm.core.interfaces import GoalParser, Planner, Tool
from edgevlm.core.types import Action, Image, Observation, RunReport, Step, Task


class PerceptionAgent:
    def __init__(self, ctx: ToolContext, planner: Planner, goal_parser: GoalParser) -> None:
        self.ctx = ctx
        self.planner = planner
        self.goal_parser = goal_parser
        self.tools: dict[str, Tool] = build_tools(ctx)

    def parse_goal(self, prompt: str) -> Task:
        return self.goal_parser.parse(prompt)

    def run(self, prompt: str, image: Image, frame_id: int = 0) -> RunReport:
        return self.run_frame(self.parse_goal(prompt), image, frame_id)

    def run_frame(self, task: Task, image: Image, frame_id: int = 0) -> RunReport:
        cfg = self.ctx.config.agent
        state = AgentState(task, image, frame_id, self.ctx.config.detector.conf_threshold)
        repeats: dict[str, int] = {}
        stop_reason: Optional[str] = None

        for index in range(cfg.max_steps):
            if cfg.time_budget_ms is not None and state.elapsed_ms > cfg.time_budget_ms:
                stop_reason = "time budget exceeded"
                break
            action = self.planner.next_action(state)
            signature = f"{action.tool}:{sorted(action.args.items())}"
            repeats[signature] = repeats.get(signature, 0) + 1
            if repeats[signature] > 2:
                stop_reason = f"planner repeated '{action.tool}' too often"
                break
            self._execute(state, index, action)
            if state.finished:
                break
        else:
            stop_reason = "max_steps reached"

        if not state.finished:
            self._execute(state, len(state.steps), Action("finish", {"reason": stop_reason or "stopped"}, "forced stop"))

        metrics = {
            "agent_total_ms": round(state.elapsed_ms, 2),
            "steps": len(state.steps),
            "vlm_calls": state.vlm_calls,
            "cache_hits": state.cache_hits,
        }
        return RunReport(
            task, frame_id, state.detections, [state.descriptions[i] for i in sorted(state.descriptions)],
            state.steps, state.final_summary, state.scene_note, metrics,
        )

    def _execute(self, state: AgentState, index: int, action: Action) -> None:
        tool = self.tools.get(action.tool)
        started = time.perf_counter()
        if tool is None:
            observation = Observation(False, f"unknown tool '{action.tool}'")
        else:
            try:
                observation = tool.run(state, **action.args)
            except (EdgeVlmError, TypeError) as exc:  # TypeError = wrong tool arguments
                observation = Observation(False, f"{type(exc).__name__}: {exc}")
        state.steps.append(Step(index, action, observation, (time.perf_counter() - started) * 1000.0))
