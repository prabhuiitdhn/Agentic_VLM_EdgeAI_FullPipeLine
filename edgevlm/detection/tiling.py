"""Tiled detection: run the detector on overlapping tiles to find SMALL objects.

Why: a 4K frame letterboxed to 640 shrinks a distant object to a few pixels. Tiling keeps
native resolution at the cost of N inferences. The agent only uses it as a *fallback*
after a normal pass found nothing (reflection), never by default.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from edgevlm.core.interfaces import Detector
from edgevlm.core.types import BBox, Detection, Image
from edgevlm.detection.postprocess import batched_nms


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    stride = max(1, int(tile * (1.0 - overlap)))
    origins = list(range(0, length - tile + 1, stride))
    if origins[-1] != length - tile:
        origins.append(length - tile)
    return origins


def detect_tiled(
    detector: Detector,
    image: Image,
    tile: int,
    overlap: float,
    iou_threshold: float,
    conf_threshold: Optional[float] = None,
    classes: Optional[Sequence[str]] = None,
) -> list[Detection]:
    h, w = image.shape[:2]
    found: list[Detection] = []
    for y0 in tile_origins(h, tile, overlap):
        for x0 in tile_origins(w, tile, overlap):
            crop = image[y0 : y0 + tile, x0 : x0 + tile]
            for d in detector.detect(crop, conf_threshold, classes):
                b = d.bbox
                found.append(
                    Detection(BBox(b.x1 + x0, b.y1 + y0, b.x2 + x0, b.y2 + y0), d.label, d.class_id, d.score)
                )
    if not found:
        return []
    boxes = np.array([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in found], dtype=np.float32)
    scores = np.array([d.score for d in found], dtype=np.float32)
    class_ids = np.array([d.class_id for d in found], dtype=np.int64)
    keep = batched_nms(boxes, scores, class_ids, iou_threshold)
    return [found[i] for i in keep]
