"""Plain data objects shared by every layer.

Convention: images are numpy uint8 arrays in BGR order, HxWx3 (OpenCV convention).
Boxes are absolute pixel coordinates (x1, y1, x2, y2) in the *original* image.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional

import numpy as np

Image = np.ndarray


@dataclass(frozen=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def iou(self, other: "BBox") -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def clip(self, width: int, height: int) -> "BBox":
        return BBox(
            min(max(self.x1, 0.0), width),
            min(max(self.y1, 0.0), height),
            min(max(self.x2, 0.0), width),
            min(max(self.y2, 0.0), height),
        )

    def padded(self, ratio: float, width: int, height: int) -> "BBox":
        """Grow the box by `ratio` of its size on each side (context for the VLM), then clip."""
        dx, dy = self.width * ratio, self.height * ratio
        return BBox(self.x1 - dx, self.y1 - dy, self.x2 + dx, self.y2 + dy).clip(width, height)

    def to_int(self) -> tuple[int, int, int, int]:
        return int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2))

    def to_list(self) -> list[float]:
        return [round(self.x1, 2), round(self.y1, 2), round(self.x2, 2), round(self.y2, 2)]


@dataclass(frozen=True)
class Detection:
    bbox: BBox
    label: str
    class_id: int
    score: float
    track_id: Optional[int] = None

    def with_track(self, track_id: int) -> "Detection":
        return replace(self, track_id=track_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "class_id": self.class_id,
            "score": round(float(self.score), 4),
            "bbox": self.bbox.to_list(),
            "track_id": self.track_id,
        }


@dataclass
class ObjectDescription:
    detection: Detection
    summary: str
    attributes: dict[str, str] = field(default_factory=dict)
    matches_query: Optional[bool] = None  # VLM's verdict on "is this really a <label>?"
    valid: bool = True  # False -> VLM output could not be parsed into the schema
    from_cache: bool = False
    raw_text: str = ""
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "detection": self.detection.to_dict(),
            "summary": self.summary,
            "attributes": self.attributes,
            "matches_query": self.matches_query,
            "valid": self.valid,
            "from_cache": self.from_cache,
            "latency_ms": round(self.latency_ms, 2),
        }


@dataclass
class Task:
    """Structured form of the user's natural-language request."""

    raw_prompt: str
    targets: list[str] = field(default_factory=list)  # detector labels to look for
    unresolved: list[str] = field(default_factory=list)  # phrases the detector can't recognise
    aspects: list[str] = field(default_factory=list)  # what to describe (color, condition, ...)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Action:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    thought: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "args": self.args, "thought": self.thought}


@dataclass
class Observation:
    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class Step:
    index: int
    action: Action
    observation: Observation
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action.to_dict(),
            "ok": self.observation.ok,
            "observation": self.observation.message,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


@dataclass
class RunReport:
    task: Task
    frame_id: int
    detections: list[Detection]
    descriptions: list[ObjectDescription]
    steps: list[Step]
    final_summary: str
    scene_note: Optional[str] = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task.to_dict(),
            "frame_id": self.frame_id,
            "final_summary": self.final_summary,
            "scene_note": self.scene_note,
            "detections": [d.to_dict() for d in self.detections],
            "descriptions": [d.to_dict() for d in self.descriptions],
            "agent_trace": [s.to_dict() for s in self.steps],
            "metrics": self.metrics,
        }
