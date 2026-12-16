"""Frame sources and the multi-frame (video) runner that demonstrates VLM-call savings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2

from edgevlm.agent.agent import PerceptionAgent
from edgevlm.core.types import Image, RunReport

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def iter_frames(source: Path, every_n: int = 1, max_frames: int | None = None) -> Iterator[tuple[int, Image]]:
    """Yield (frame_id, BGR image) from a video file or a folder of images."""
    count = 0
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
        for i, path in enumerate(files):
            if i % every_n:
                continue
            image = cv2.imread(str(path))
            if image is not None:
                yield i, image
                count += 1
                if max_frames and count >= max_frames:
                    return
        return
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {source}")
    try:
        i = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if i % every_n == 0:
                yield i, frame
                count += 1
                if max_frames and count >= max_frames:
                    break
            i += 1
    finally:
        capture.release()


@dataclass
class VideoResult:
    reports: list[RunReport]
    frames: int
    vlm_calls: int
    cache_hits: int
    naive_vlm_calls: int  # one call per described object per frame, no memory

    @property
    def saved_pct(self) -> float:
        return 0.0 if self.naive_vlm_calls == 0 else 100.0 * (1 - self.vlm_calls / self.naive_vlm_calls)


def run_video(agent: PerceptionAgent, prompt: str, frames: Iterator[tuple[int, Image]]) -> VideoResult:
    task = agent.parse_goal(prompt)
    reports: list[RunReport] = []
    for frame_id, image in frames:
        reports.append(agent.run_frame(task, image, frame_id))
    calls = sum(r.metrics["vlm_calls"] for r in reports)
    hits = sum(r.metrics["cache_hits"] for r in reports)
    return VideoResult(reports, len(reports), calls, hits, calls + hits)
