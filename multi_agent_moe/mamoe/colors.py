"""Colour naming from words and from pixels, and a soft similarity between colour names.

Why a pixel colour expert exists: the 256M VLM sometimes names a colour wrongly (e.g. silver car -> "White"),
while pixel statistics are exact about colour but cannot name objects. Their errors are INDEPENDENT, which is what
makes a mixture of them useful (two copies of the same VLM would make correlated mistakes).
"""
from __future__ import annotations

import re
from typing import Optional

import cv2
import numpy as np

CANON = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "beige", "white", "silver", "gray", "black"]

_WORDS = {
    "red": "red", "maroon": "red", "crimson": "red", "burgundy": "red", "scarlet": "red",
    "orange": "orange", "yellow": "yellow", "gold": "yellow", "golden": "yellow", "amber": "yellow",
    "green": "green", "olive": "green", "lime": "green",
    "blue": "blue", "navy": "blue", "cyan": "blue", "teal": "blue", "turquoise": "blue", "aqua": "blue",
    "purple": "purple", "violet": "purple", "lilac": "purple", "magenta": "purple",
    "pink": "pink", "brown": "brown", "tan": "beige", "beige": "beige", "cream": "beige", "khaki": "beige",
    "white": "white", "silver": "silver", "gray": "gray", "grey": "gray", "black": "black",
}
_NEIGHBOURS = [{"white", "silver", "gray"}, {"gray", "black"}, {"orange", "yellow"}, {"red", "pink"}, {"brown", "beige"}]


def normalize_color(text: str) -> list[str]:
    """Free text -> canonical colour names in order of appearance ('White and brown shirt' -> ['white','brown'])."""
    found: list[str] = []
    for word in re.findall(r"[a-z]+", (text or "").lower()):
        name = _WORDS.get(word)
        if name and name not in found:
            found.append(name)
    return found


def color_similarity(a: str, b: str) -> float:
    """1.0 same, 0.5 perceptual neighbours (white~silver~gray ...), else 0."""
    if a == b:
        return 1.0
    return 0.5 if any(a in g and b in g for g in _NEIGHBOURS) else 0.0


def _label_pixels(hsv: np.ndarray) -> np.ndarray:
    """OpenCV HSV (H 0-179, S/V 0-255) -> index into CANON for every pixel."""
    h, s, v = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    idx = np.full(len(h), CANON.index("gray"), dtype=int)
    chroma = s >= 45
    # chromatic hues
    hue_rules = [("red", (h <= 6) | (h >= 170)), ("orange", (h > 6) & (h <= 18)), ("yellow", (h > 18) & (h <= 34)),
                 ("green", (h > 34) & (h <= 85)), ("blue", (h > 85) & (h <= 130)), ("purple", (h > 130) & (h < 170))]
    for name, mask in hue_rules:
        idx[chroma & mask] = CANON.index(name)
    idx[chroma & (h >= 5) & (h <= 25) & (v < 140)] = CANON.index("brown")
    idx[chroma & (h >= 10) & (h <= 30) & (s < 90) & (v >= 170)] = CANON.index("beige")
    idx[chroma & ((h >= 160) | (h <= 6)) & (s < 120) & (v >= 170)] = CANON.index("pink")
    # achromatic
    achro = ~chroma
    idx[achro & (v >= 200)] = CANON.index("white")
    idx[achro & (v >= 140) & (v < 200)] = CANON.index("silver")
    idx[achro & (v < 140)] = CANON.index("gray")
    idx[v < 55] = CANON.index("black")
    return idx


def pixel_color_histogram(bgr: np.ndarray, inset: float = 0.15, max_side: int = 64) -> dict[str, float]:
    """Fraction of pixels per colour name over the central region of a crop (the edges are mostly background)."""
    h, w = bgr.shape[:2]
    dy, dx = int(h * inset), int(w * inset)
    core = bgr[dy:max(dy + 1, h - dy), dx:max(dx + 1, w - dx)]
    scale = max_side / max(core.shape[:2])
    if scale < 1:
        core = cv2.resize(core, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    counts = np.bincount(_label_pixels(hsv), minlength=len(CANON)).astype(float)
    counts /= max(counts.sum(), 1.0)
    return {name: float(c) for name, c in zip(CANON, counts) if c > 0}


def top_color(hist: dict[str, float]) -> tuple[Optional[str], float]:
    if not hist:
        return None, 0.0
    name = max(hist, key=hist.get)
    return name, hist[name]
