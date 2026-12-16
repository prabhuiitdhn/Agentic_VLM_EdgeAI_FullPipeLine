"""Selection policy (Strategy pattern): which detections deserve an expensive VLM call?

Ranking score = confidence * sqrt(area / image_area): prefer big, confident objects (a tiny
box gives the VLM almost no pixels to describe). This is the first lever for cutting VLM
calls; caching/tracking (memory.py) is the second.
"""
from __future__ import annotations

import math
from typing import Sequence

from edgevlm.core.interfaces import SelectionPolicy
from edgevlm.core.types import Detection


class TopKAreaPolicy(SelectionPolicy):
    def __init__(self, k: int, min_area_px: int) -> None:
        self.k = k
        self.min_area_px = min_area_px

    def select(self, detections: Sequence[Detection], image_shape: tuple[int, ...]) -> list[Detection]:
        image_area = float(image_shape[0] * image_shape[1])
        eligible = [d for d in detections if d.bbox.area >= self.min_area_px]
        ranked = sorted(eligible, key=lambda d: d.score * math.sqrt(d.bbox.area / image_area), reverse=True)
        return ranked[: self.k]
