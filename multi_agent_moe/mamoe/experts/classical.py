"""Classical-CV experts: no neural network, deterministic, ~milliseconds.

PixelExpert    - colour from pixel statistics (independent of the VLM => its errors are not correlated with the VLM's).
GeometryExpert - position and relative size straight from the box (exact: asking a VLM would only add noise).

Using the right tool for each fact IS the mixture-of-experts idea: not every expert has to be a neural net.
"""
from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from mamoe.beliefs import normalize_belief
from mamoe.blackboard import Region
from mamoe.claims import Claim
from mamoe.colors import color_similarity, pixel_color_histogram, top_color
from mamoe.experts.base import Expert


def image_quality(img: np.ndarray) -> dict[str, float]:
    """Cheap whole-image trust signals for colour: brightness and dynamic range of the V channel.

    Thresholds come from physical reasoning, NOT from tuning on the stress set: colour is unreliable when the scene is dark
    (mean V < ~45-90) or has a compressed dynamic range (p95-p5 < ~80-140), the signature of fog/haze and low light.
    """
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    p5, p95 = np.percentile(v, [5, 95])
    rng, mean_v = float(p95 - p5), float(v.mean())
    q_range = float(np.clip((rng - 80.0) / 60.0, 0.0, 1.0))
    q_dark = float(np.clip((mean_v - 45.0) / 45.0, 0.0, 1.0))
    return {"range": round(rng, 1), "mean_v": round(mean_v, 1), "quality": round(min(q_range, q_dark), 3)}


class PixelExpert(Expert):
    kind = "pixel"
    SATURATION = 0.6  # a colour covering >= 60 % of the core region counts as fully dominant

    def __init__(self, name: str, quality_aware: bool = True) -> None:
        super().__init__(name)
        self.quality_aware = quality_aware
        self._quality_cache: tuple[Optional[np.ndarray], dict[str, float]] = (None, {})

    def _quality(self) -> dict[str, float]:
        # Keep a reference to the image and compare identity: keying on id() is a bug, because Python reuses the id
        # of a freed array, so a NEW frame could silently inherit the previous frame's quality score.
        image = self.board.image
        if self._quality_cache[0] is not image:
            self._quality_cache = (image, image_quality(image))
        return self._quality_cache[1]

    def competence(self, aspect: str) -> float:
        return 0.85 if aspect == "color" else 0.0

    def competence_for(self, region: Region, aspect: str) -> tuple[float, str]:
        base = self.competence(aspect)
        if aspect != "color" or not self.quality_aware:
            return base, ""
        q = self._quality()
        trusted = base * (0.1 + 0.9 * q["quality"])
        return trusted, f"image quality {q['quality']:.2f}: V range {q['range']:.0f}, mean V {q['mean_v']:.0f}"

    def prior_cost_ms(self, aspect: str) -> float:
        return 5.0

    def answer(self, region: Region, aspect: str) -> Claim:
        start = time.perf_counter()
        hist = pixel_color_histogram(self.board.crop(region.id))
        name, share = top_color(hist)
        ms = (time.perf_counter() - start) * 1000.0
        self.real_calls += 1
        top3 = dict(sorted(hist.items(), key=lambda kv: -kv[1])[:3])
        return Claim(f"{region.id}:{aspect}", region.id, aspect, self.name, name or "", min(1.0, share / self.SATURATION),
                     raw=f"top colours {({k: round(v, 2) for k, v in top3.items()})}",
                     evidence={"histogram": {k: round(v, 3) for k, v in top3.items()}}, charged_ms=ms)

    def assess(self, region: Region, aspect: str, options: list[str], look: int) -> tuple[dict[str, float], str, float]:
        """Judge candidate colours with MEASUREMENTS: how much of the object's pixels read as each candidate?

        look 2 = second look: re-measure a tighter central region (less background contamination).
        Self-knowledge: in a dark / low-contrast scene this agent knows its measurement is unreliable, so it flattens its
        own belief (tempering) instead of pretending to be sure. That is what lets it concede honestly."""
        if aspect != "color":
            return super().assess(region, aspect, options, look)
        start = time.perf_counter()
        hist = pixel_color_histogram(self.board.crop(region.id), inset=0.15 if look == 1 else 0.30)
        soft = {o: sum(share * color_similarity(o, c) for c, share in hist.items()) for o in options}
        belief = normalize_belief(soft, options)
        temper = 1.0
        if self.quality_aware:
            q = self._quality()["quality"]
            temper = 0.2 + 0.8 * q
            belief = normalize_belief({o: p ** temper for o, p in belief.items()}, options, floor=0.0)
        self.real_calls += 1
        ms = (time.perf_counter() - start) * 1000.0
        shown = ", ".join(f"{o} {soft[o] * 100:.0f}%" for o in options)
        reason = f"measured pixel share: {shown}" + ("" if temper == 1.0 else f" (distrust: lighting quality {self._quality()['quality']:.2f})")
        return belief, reason, ms


class GeometryExpert(Expert):
    kind = "geometry"

    def competence(self, aspect: str) -> float:
        return {"position": 1.0, "size": 0.9}.get(aspect, 0.0)

    def prior_cost_ms(self, aspect: str) -> float:
        return 1.0

    def answer(self, region: Region, aspect: str) -> Claim:
        h, w = self.board.image.shape[:2]
        x1, y1, x2, y2 = region.bbox
        if aspect == "position":
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            horiz = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
            vert = "upper" if cy < 1 / 3 else ("lower" if cy > 2 / 3 else "middle")
            value = "center" if (horiz, vert) == ("center", "middle") else (
                f"{vert} center" if horiz == "center" else (horiz if vert == "middle" else f"{vert} {horiz}"))
        else:  # size relative to the image
            frac = max(0.0, (x2 - x1) * (y2 - y1)) / (w * h)
            value = "small" if frac < 0.02 else ("medium" if frac < 0.10 else "large")
        self.real_calls += 1
        return Claim(f"{region.id}:{aspect}", region.id, aspect, self.name, value, 1.0, raw=value, charged_ms=0.05)
