"""Agent tools (Command pattern): each tool is one small class with one job.

Tools share dependencies through `ToolContext` (explicit dependency injection, no globals).
A tool mutates the AgentState and returns an Observation. Expected failures (budget, a useless
VLM answer) are *observations*, not exceptions, so the planner can react to them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from edgevlm.agent.geometry import describe_position
from edgevlm.agent.memory import ObjectMemory, crop_signature, prompt_key
from edgevlm.agent.state import AgentState
from edgevlm.agent.tracker import IouTracker
from edgevlm.core.config import AppConfig
from edgevlm.core.errors import ToolError
from edgevlm.core.interfaces import Detector, SelectionPolicy, Tool, VLM
from edgevlm.core.types import ObjectDescription, Observation
from edgevlm.detection.tiling import detect_tiled
from edgevlm.runtime.profiler import Profiler
from edgevlm.vlm.answers import clean_answer, is_none_answer, parse_yes_no, valid_caption
from edgevlm.vlm.prompts import CAPTION_TOKENS, VERIFY_TOKENS, PromptBuilder


@dataclass
class ToolContext:
    config: AppConfig
    detector: Detector
    vlm: VLM
    memory: ObjectMemory
    tracker: IouTracker
    policy: SelectionPolicy
    profiler: Profiler


class DetectTool(Tool):
    name = "detect"
    description = "Run the object detector for the task's target labels (optionally with a custom confidence)."

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    def run(self, state: AgentState, conf: Optional[float] = None) -> Observation:
        if conf is not None:
            state.conf_threshold = float(conf)
            state.lowered_conf = state.lowered_conf or conf < self.ctx.config.detector.conf_threshold
        classes = state.task.targets or None
        with self.ctx.profiler.stage("agent.detect"):
            found = self.ctx.detector.detect(state.image, state.conf_threshold, classes)
        state.detect_attempts += 1
        state.detections = found
        names = sorted({d.label for d in found})
        return Observation(True, f"{len(found)} detection(s) at conf>={state.conf_threshold:.2f}: {names}",
                           {"count": len(found)})


class DetectTiledTool(Tool):
    name = "detect_tiled"
    description = "Detect on overlapping full-resolution tiles to find small objects (slower)."

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    def run(self, state: AgentState, conf: Optional[float] = None) -> Observation:
        cfg = self.ctx.config
        if conf is not None:
            state.conf_threshold = float(conf)
        classes = state.task.targets or None
        with self.ctx.profiler.stage("agent.detect_tiled"):
            found = detect_tiled(
                self.ctx.detector, state.image, cfg.agent.tile_size, cfg.agent.tile_overlap,
                cfg.detector.iou_threshold, state.conf_threshold, classes,
            )
        state.detect_attempts += 1
        state.tiled_tried = True
        state.detections = found
        return Observation(True, f"tiled pass found {len(found)} detection(s)", {"count": len(found)})


class SelectObjectsTool(Tool):
    name = "select_objects"
    description = "Pick which detections get a VLM description (top-k by confidence x size) and assign track ids."

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    def run(self, state: AgentState) -> Observation:
        tracked = self.ctx.tracker.update(state.detections, state.frame_id)
        state.detections = tracked
        state.selected = self.ctx.policy.select(tracked, state.image.shape)
        state.selection_done = True
        skipped = len(tracked) - len(state.selected)
        return Observation(
            True,
            f"selected {len(state.selected)} of {len(tracked)} (skipped {skipped}: too small or beyond top-k)",
            {"selected": len(state.selected)},
        )


class DescribeObjectTool(Tool):
    """One 'VLM visit' = several short questions about the SAME crop.

    caption (always) + one question per requested aspect + optional yes/no check. The vision
    encoder runs once for the crop (feature cache inside the VLM); each extra question only pays
    prefill + a few decode tokens. `position` is computed from the box, not asked.
    """

    name = "describe_object"
    description = "Crop one selected object and ask the VLM short questions about it."

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    def run(self, state: AgentState, index: int) -> Observation:
        if not 0 <= index < len(state.selected):
            raise ToolError(f"describe_object index {index} out of range (selected={len(state.selected)})")
        det = state.selected[index]
        cfg = self.ctx.config
        h, w = state.image.shape[:2]
        x1, y1, x2, y2 = det.bbox.padded(cfg.agent.crop_padding, w, h).to_int()
        crop = state.image[y1:y2, x1:x2]
        if crop.size == 0:
            state.descriptions[index] = ObjectDescription(det, "empty crop", valid=False)
            return Observation(False, f"object {index}: empty crop")

        aspects = state.task.aspects
        vlm_aspects = PromptBuilder.vlm_aspects(aspects)
        verify = cfg.agent.vlm_verify
        key = prompt_key(f"{det.label}|{vlm_aspects}|verify={verify}")
        signature = crop_signature(crop)

        cached = self.ctx.memory.lookup(det, signature, key, state.frame_id)
        if cached is not None:
            cached.attributes = self._with_position(cached.attributes, aspects, det, w, h)
            state.descriptions[index] = cached
            state.cache_hits += 1
            self.ctx.profiler.incr("vlm.cache_hits")
            return Observation(True, f"object {index} ({det.label}): reused cached description")

        if state.vlm_calls >= cfg.agent.max_vlm_calls:
            return Observation(False, "VLM call budget exhausted")

        started = time.perf_counter()
        state.vlm_calls += 1
        self.ctx.profiler.incr("vlm.calls")

        caption = clean_answer(self._ask(crop, PromptBuilder.caption_prompt(det.label), CAPTION_TOKENS))
        if not valid_caption(caption):  # reflection: a one-word caption is useless -> ask more explicitly
            caption = clean_answer(self._ask(crop, PromptBuilder.caption_prompt(det.label, strict=True), CAPTION_TOKENS))
        valid = valid_caption(caption)

        attributes: dict[str, str] = {}
        for aspect in vlm_aspects:
            question, max_tokens = PromptBuilder.aspect_question(aspect, det.label)  # type: ignore[misc]
            answer = clean_answer(self._ask(crop, question, max_tokens))
            attributes[aspect] = "none" if is_none_answer(answer) else answer
        attributes = self._with_position(attributes, aspects, det, w, h)

        matches: Optional[bool] = None
        if verify:
            matches = parse_yes_no(self._ask(crop, PromptBuilder.verify_prompt(det.label), VERIFY_TOKENS))

        desc = ObjectDescription(det, caption, attributes, matches, valid, False, caption,
                                 (time.perf_counter() - started) * 1000.0)
        state.descriptions[index] = desc
        self.ctx.memory.store(signature, key, state.frame_id, desc)
        note = "" if matches is None else f", VLM check says {'yes' if matches else 'no'}"
        return Observation(valid, f"object {index} ({det.label}) described in {desc.latency_ms:.0f} ms{note}; valid={valid}")

    def _ask(self, crop, prompt: str, max_tokens: int) -> str:
        with self.ctx.profiler.stage("agent.vlm_question"):
            self.ctx.profiler.incr("vlm.questions")
            return self.ctx.vlm.describe(crop, prompt, max_tokens)

    @staticmethod
    def _with_position(attributes: dict[str, str], aspects, det, width: int, height: int) -> dict[str, str]:
        out = dict(attributes)
        if "position" in aspects:
            out["position"] = describe_position(det.bbox, width, height)
        return out


class DescribeSceneTool(Tool):
    name = "describe_scene"
    description = "Ask the VLM about the WHOLE image (fallback when the detector cannot find or name the target)."

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    def run(self, state: AgentState) -> Observation:
        cfg = self.ctx.config
        if state.vlm_calls >= cfg.agent.max_vlm_calls:
            state.scene_described = True
            return Observation(False, "VLM call budget exhausted")
        with self.ctx.profiler.stage("agent.vlm_scene"):
            note = self.ctx.vlm.describe(state.image, PromptBuilder.scene_prompt(state.task.raw_prompt), cfg.vlm.max_new_tokens)
        state.vlm_calls += 1
        self.ctx.profiler.incr("vlm.calls")
        state.scene_described = True
        state.scene_note = clean_answer(note)
        return Observation(True, f"scene answer: {state.scene_note[:120]}")


class FinishTool(Tool):
    name = "finish"
    description = "Stop and compose the final report."

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    def run(self, state: AgentState, reason: str = "") -> Observation:
        state.final_summary = compose_summary(state, reason)
        state.finished = True
        return Observation(True, "finished" + (f" ({reason})" if reason else ""))


def compose_summary(state: AgentState, reason: str = "") -> str:
    task = state.task
    wanted = ", ".join(task.targets + task.unresolved) or "objects"
    described = [state.descriptions[i] for i in sorted(state.descriptions)]
    lines = [f"Request: {task.raw_prompt}"]
    if described:
        lines.append(f"Detected {len(state.detections)} object(s) for [{wanted}]; described {len(described)}:")
        for n, d in enumerate(described, 1):
            attrs = "; ".join(f"{k}: {v}" for k, v in d.attributes.items())
            flags = (" (cached)" if d.from_cache else "") + (" [VLM disagrees with detector]" if d.matches_query is False else "")
            lines.append(f"  {n}. {d.detection.label} (det {d.detection.score:.2f}){flags}: {d.summary}"
                         + (f" [{attrs}]" if attrs else ""))
    else:
        lines.append(f"No detector result for [{wanted}] "
                     f"(attempts: {state.detect_attempts}, final conf {state.conf_threshold:.2f}).")
    unselected = len(state.detections) - len(state.selected)
    if state.selected and unselected > 0:
        lines.append(f"{unselected} more detection(s) not described (policy: top-k / min-size).")
    if state.scene_note:
        lines.append(f"Whole-image answer: {state.scene_note}")
    if reason:
        lines.append(f"Stopped early: {reason}")
    return "\n".join(lines)


def build_tools(ctx: ToolContext) -> dict[str, Tool]:
    tools = [DetectTool(ctx), DetectTiledTool(ctx), SelectObjectsTool(ctx), DescribeObjectTool(ctx),
             DescribeSceneTool(ctx), FinishTool(ctx)]
    return {t.name: t for t in tools}
