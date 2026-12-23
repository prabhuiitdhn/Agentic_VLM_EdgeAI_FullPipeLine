"""Blackboard: shared, append-only knowledge that agents read and write (regions, claims, decisions, reviews).

Messages carry control ("you got the job"); the blackboard carries data (pixels, claims). Experts fetch crops from
here instead of receiving pixels in messages, which keeps messages small and the transcript readable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from mamoe.claims import Claim, Decision


@dataclass(frozen=True)
class Region:
    id: int
    label: str
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in image pixels


@dataclass
class Review:
    region_id: int
    caption: str
    synthesized: bool
    flags: list[str] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)


class Blackboard:
    def __init__(self, image: np.ndarray, regions: list[Region]) -> None:
        self.image = image
        self.regions = {r.id: r for r in regions}
        self.claims: list[Claim] = []
        self.decisions: dict[tuple[int, str], Decision] = {}
        self.reviews: dict[int, Review] = {}
        self.warnings: list[str] = []

    def crop(self, region_id: int, padding: float = 0.0) -> np.ndarray:
        r = self.regions[region_id]
        h, w = self.image.shape[:2]
        x1, y1, x2, y2 = r.bbox
        dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
        ix1, iy1 = int(max(0, round(x1 - dx))), int(max(0, round(y1 - dy)))
        ix2, iy2 = int(min(w, round(x2 + dx))), int(min(h, round(y2 + dy)))
        return self.image[iy1:max(iy2, iy1 + 1), ix1:max(ix2, ix1 + 1)]

    def region_decisions(self, region_id: int) -> dict[str, Decision]:
        return {a: d for (rid, a), d in self.decisions.items() if rid == region_id}

    def get_region(self, region_id: int) -> Optional[Region]:
        return self.regions.get(region_id)
