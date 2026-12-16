"""Minimal IoU tracker: gives detections a stable `track_id` across video frames.

Why in a VLM project? Identity lets us describe an object ONCE and reuse the description
while it stays visually the same -> far fewer VLM calls on video.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from edgevlm.core.types import BBox, Detection


@dataclass
class _Track:
    track_id: int
    label: str
    bbox: BBox
    last_frame: int


class IouTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 5) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, detections: Sequence[Detection], frame_id: int) -> list[Detection]:
        self._tracks = [t for t in self._tracks if frame_id - t.last_frame <= self.max_age]
        pairs = []
        for di, det in enumerate(detections):
            for ti, track in enumerate(self._tracks):
                if track.label == det.label:
                    iou = det.bbox.iou(track.bbox)
                    if iou >= self.iou_threshold:
                        pairs.append((iou, di, ti))
        pairs.sort(reverse=True)  # greedy: best overlaps first
        assigned: dict[int, _Track] = {}
        used_tracks: set[int] = set()
        for _, di, ti in pairs:
            if di not in assigned and ti not in used_tracks:
                assigned[di] = self._tracks[ti]
                used_tracks.add(ti)

        result = []
        for di, det in enumerate(detections):
            track = assigned.get(di)
            if track is None:
                track = _Track(self._next_id, det.label, det.bbox, frame_id)
                self._next_id += 1
                self._tracks.append(track)
            track.bbox, track.last_frame = det.bbox, frame_id
            result.append(det.with_track(track.track_id))
        return result
