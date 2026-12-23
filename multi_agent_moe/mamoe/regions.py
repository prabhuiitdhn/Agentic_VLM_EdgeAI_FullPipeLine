"""Where do the regions (boxes to analyse) come from?  A real detector, a JSON file, or the whole image."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from mamoe import adapters
from mamoe.blackboard import Region


def regions_from_file(path: str | Path) -> list[Region]:
    """[{"label": "car", "bbox": [x1, y1, x2, y2]}, ...]"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Region(i + 1, d["label"], tuple(float(v) for v in d["bbox"])) for i, d in enumerate(data)]


def whole_image(image: np.ndarray) -> list[Region]:
    h, w = image.shape[:2]
    return [Region(1, "object", (0.0, 0.0, float(w), float(h)))]


def regions_from_detector(image: np.ndarray, conf: float = 0.3, max_regions: int = 6, labels: Optional[Sequence[str]] = None,
                          min_area_frac: float = 0.002, threads: int = 0) -> list[Region]:
    """Run the real YOLOX detector (models/detector) and keep the most important objects first.

    Importance = score x sqrt(area / image area): big, confident objects first. The ORDER matters: the coordinator hands jobs to
    the agents region by region, so under a latency budget the least important objects are the ones that get cut."""
    detector = adapters.load_detector(threads=threads)
    found = detector.detect(image, conf_threshold=conf, classes=list(labels) if labels else None)
    h, w = image.shape[:2]
    keep = [d for d in found if d.bbox.area >= min_area_frac * w * h]
    keep.sort(key=lambda d: -d.score * math.sqrt(d.bbox.area / (w * h)))
    return [Region(i + 1, d.label, (d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2)) for i, d in enumerate(keep[:max_regions])]
