"""Geometry helpers: facts we can compute exactly from the box, so we never spend a VLM call on them."""
from __future__ import annotations

from edgevlm.core.types import BBox


def describe_position(box: BBox, width: int, height: int) -> str:
    cx = (box.x1 + box.x2) / 2 / width
    cy = (box.y1 + box.y2) / 2 / height
    horizontal = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
    vertical = "upper" if cy < 1 / 3 else ("lower" if cy > 2 / 3 else "middle")
    if horizontal == "center" and vertical == "middle":
        return "center of the image"
    if horizontal == "center":
        return f"{vertical} center"
    if vertical == "middle":
        return horizontal
    return f"{vertical} {horizontal}"
