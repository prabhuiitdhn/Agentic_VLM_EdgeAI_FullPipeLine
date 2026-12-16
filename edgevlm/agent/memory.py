"""Object memory: avoid calling the VLM again for an object that still looks the same.

Key = (prompt, signature of the crop). The signature = 64-bit difference hash (structure) + mean
BGR colour (dHash alone is colour-blind). A hit needs: same prompt (so same label and aspects),
hash within `hash_distance` bits, colour within tolerance, and a stored entry younger than
`refresh_every_n_frames` (so slow changes eventually get re-checked).
Trade-off (say this in interviews): a small hash distance = safe but few hits; a large one
= many hits but may reuse a stale description when the object really changed.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np

from edgevlm.core.config import CacheConfig
from edgevlm.core.types import Detection, Image, ObjectDescription


def dhash(image_bgr: Image, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def prompt_key(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


COLOUR_TOLERANCE = 30.0  # max per-channel difference of the mean colour (0-255)


@dataclass(frozen=True)
class CropSignature:
    """Structure (dHash, grayscale gradients) + colour (mean BGR). dHash alone is colour-blind."""

    hash: int
    mean_bgr: tuple[float, float, float]

    def close_to(self, other: "CropSignature", max_hamming: int) -> bool:
        colour_gap = max(abs(a - b) for a, b in zip(self.mean_bgr, other.mean_bgr))
        return hamming(self.hash, other.hash) <= max_hamming and colour_gap <= COLOUR_TOLERANCE


def crop_signature(image_bgr: Image) -> CropSignature:
    mean = image_bgr.reshape(-1, 3).mean(axis=0)
    return CropSignature(dhash(image_bgr), (float(mean[0]), float(mean[1]), float(mean[2])))


@dataclass
class _Entry:
    signature: CropSignature
    key: str
    frame_id: int
    description: ObjectDescription


class ObjectMemory:
    def __init__(self, config: CacheConfig) -> None:
        self._cfg = config
        self._entries: "OrderedDict[int, _Entry]" = OrderedDict()
        self._counter = 0
        self.hits = 0
        self.misses = 0

    def lookup(
        self, detection: Detection, signature: CropSignature, key: str, frame_id: int
    ) -> Optional[ObjectDescription]:
        if not self._cfg.enabled:
            return None
        for entry_id in reversed(self._entries):  # newest first
            entry = self._entries[entry_id]
            if entry.key != key:
                continue
            if frame_id - entry.frame_id >= self._cfg.refresh_every_n_frames:
                continue
            if entry.signature.close_to(signature, self._cfg.hash_distance):
                self._entries.move_to_end(entry_id)
                self.hits += 1
                return replace(entry.description, detection=detection, from_cache=True, latency_ms=0.0)
        self.misses += 1
        return None

    def store(self, signature: CropSignature, key: str, frame_id: int, description: ObjectDescription) -> None:
        if not self._cfg.enabled or not description.valid:
            return  # never cache garbage
        self._counter += 1
        self._entries[self._counter] = _Entry(signature, key, frame_id, description)
        while len(self._entries) > self._cfg.max_entries:
            self._entries.popitem(last=False)
