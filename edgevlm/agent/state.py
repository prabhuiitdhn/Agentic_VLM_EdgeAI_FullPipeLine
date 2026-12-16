"""The agent's working memory for ONE frame: what it knows and what it has already tried."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from edgevlm.core.types import Detection, Image, ObjectDescription, Step, Task


@dataclass
class AgentState:
    task: Task
    image: Image
    frame_id: int
    conf_threshold: float

    detections: list[Detection] = field(default_factory=list)
    selected: list[Detection] = field(default_factory=list)
    descriptions: dict[int, ObjectDescription] = field(default_factory=dict)  # index into `selected`

    detect_attempts: int = 0
    lowered_conf: bool = False
    tiled_tried: bool = False
    selection_done: bool = False
    scene_described: bool = False
    scene_note: Optional[str] = None

    steps: list[Step] = field(default_factory=list)
    vlm_calls: int = 0
    cache_hits: int = 0
    notes: list[str] = field(default_factory=list)
    final_summary: str = ""
    finished: bool = False
    started_at: float = field(default_factory=time.perf_counter)

    @property
    def pending(self) -> list[int]:
        return [i for i in range(len(self.selected)) if i not in self.descriptions]

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started_at) * 1000.0

    def summary_line(self) -> str:
        """One-line situation report (used when an LLM has to choose the next action)."""
        return (
            f"goal='{self.task.raw_prompt}'; targets={self.task.targets}; detections={len(self.detections)}; "
            f"selected={len(self.selected)}; described={len(self.descriptions)}; "
            f"detect_attempts={self.detect_attempts}; scene_described={self.scene_described}"
        )
