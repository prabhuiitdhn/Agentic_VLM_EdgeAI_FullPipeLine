"""Real-time layer: run the multi-agent system on a VIDEO STREAM under a hard latency budget on a small CPU.

Honest framing (read this before quoting numbers): a VLM answer costs ~1 s per object on a CPU, so "30 FPS" is impossible for the
mixture. What IS achievable, and what production systems do:
  * the DETECTOR runs on every frame it can (hot path, ~20 ms),
  * the AGENTS run on a background worker (cold path), never blocking the camera loop,
  * newest-frame-wins queue: if the worker is busy the older pending frame is DROPPED, so latency never accumulates,
  * a TEMPORAL CACHE reuses decisions for objects that look unchanged, so steady scenes cost ~0 VLM calls,
  * a per-frame DEADLINE makes the agents degrade (fewer experts / no debate) instead of overrunning; degraded results are
    flagged and NOT cached, so later frames refine them (progressive completion / anytime behaviour).
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from mamoe.blackboard import Region
from mamoe.report import Report
from mamoe.system import MultiAgentSystem, _rss_mb


@dataclass
class _Entry:
    label: str
    bbox: tuple[float, float, float, float]
    signature: tuple[float, float, float]
    computed_frame: int
    attributes: dict[str, Any]
    caption: str


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def crop_signature(image: np.ndarray, bbox: Sequence[float]) -> tuple[float, float, float]:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(max(0, bbox[0])), int(max(0, bbox[1])), int(min(w, bbox[2])), int(min(h, bbox[3])))
    crop = image[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
    m = crop.reshape(-1, 3).mean(axis=0)
    return float(m[0]), float(m[1]), float(m[2])


class TemporalCache:
    """Same label + overlapping box + similar mean colour + recently computed  =>  reuse the decisions (no agent calls).

    The age limit (`ttl_frames`) forces periodic re-verification so a slowly changing object is not trusted forever.
    Trade-off: a loose colour tolerance gives more hits but may keep a stale answer after the object really changed."""

    def __init__(self, ttl_frames: int = 15, iou: float = 0.5, color_tol: float = 30.0, max_entries: int = 64) -> None:
        self.ttl_frames, self.iou, self.color_tol, self.max_entries = ttl_frames, iou, color_tol, max_entries
        self.entries: list[_Entry] = []

    def lookup(self, frame_id: int, label: str, bbox: Sequence[float], signature: Sequence[float]) -> Optional[_Entry]:
        best, best_iou = None, 0.0
        for e in self.entries:
            if e.label != label or frame_id - e.computed_frame >= self.ttl_frames:
                continue
            if max(abs(a - b) for a, b in zip(e.signature, signature)) > self.color_tol:
                continue
            v = _iou(e.bbox, bbox)
            if v >= self.iou and v > best_iou:
                best, best_iou = e, v
        if best is not None:
            best.bbox = tuple(bbox)  # follow the object as it moves (tracking by overlap)
        return best

    def store(self, frame_id: int, label: str, bbox: Sequence[float], signature: Sequence[float], attributes: dict, caption: str) -> None:
        self.entries = [e for e in self.entries if not (e.label == label and _iou(e.bbox, bbox) >= self.iou)]  # replace stale twin
        self.entries.append(_Entry(label, tuple(bbox), tuple(signature), frame_id, attributes, caption))
        self.entries = self.entries[-self.max_entries:]


@dataclass
class FrameResult:
    frame_id: int
    arrival: float
    started: Optional[float] = None
    finished: Optional[float] = None
    dropped: bool = False
    regions: list[dict[str, Any]] = field(default_factory=list)
    cache_hits: int = 0
    agent_regions: int = 0
    degraded: bool = False
    mixture_ms: float = 0.0
    detector_ms: float = 0.0
    report: Optional[Report] = field(default=None, repr=False)

    @property
    def latency_ms(self) -> Optional[float]:
        return None if self.finished is None else (self.finished - self.arrival) * 1000.0

    @property
    def queue_ms(self) -> Optional[float]:
        return None if self.started is None else (self.started - self.arrival) * 1000.0


class RealtimePipeline:
    def __init__(self, system: MultiAgentSystem, aspects: Sequence[str], region_provider: Callable[[np.ndarray], list[Region]],
                 frame_budget_ms: Optional[float] = None, cache: Optional[TemporalCache] = None, queue_size: int = 1,
                 with_caption: bool = False, clock: Callable[[], float] = time.perf_counter) -> None:
        self.system, self.aspects, self.provider = system, list(aspects), region_provider
        self.frame_budget_ms, self.cache, self.with_caption, self.clock = frame_budget_ms, cache, with_caption, clock
        self.results: list[FrameResult] = []
        self._queue: deque[tuple[int, np.ndarray, FrameResult]] = deque(maxlen=queue_size)
        self._cv = threading.Condition()
        self._stop = False
        self._busy = False
        self._thread = threading.Thread(target=self._loop, name="mamoe-worker", daemon=True)

    # ---- producer side (camera loop): never blocks --------------------------------------------------------
    def start(self) -> None:
        if self._thread.ident is None:  # idempotent: starting a running pipeline is a no-op
            self._thread.start()

    def submit(self, frame_id: int, image: np.ndarray) -> bool:
        """Offer a frame. Returns True if it was queued without dropping anything. Newest frame wins: a pending older frame is dropped."""
        record = FrameResult(frame_id, self.clock())
        with self._cv:
            dropped_older = len(self._queue) == self._queue.maxlen
            if dropped_older:
                _, _, old = self._queue[0]
                old.dropped = True
                self.results.append(old)
            self._queue.append((frame_id, image, record))
            self._cv.notify()
        return not dropped_older

    def drain(self, timeout_s: float = 60.0) -> None:
        end = self.clock() + timeout_s
        with self._cv:
            while (self._queue or self._busy) and self.clock() < end:
                self._cv.wait(timeout=0.1)

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(timeout=10)

    # ---- worker side --------------------------------------------------------------------------------------
    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._stop:
                    self._cv.wait()
                if self._stop and not self._queue:
                    return
                frame_id, image, record = self._queue.popleft()
                self._busy = True
            try:
                self._process(frame_id, image, record)
            finally:
                with self._cv:
                    self._busy = False
                    self.results.append(record)
                    self._cv.notify_all()

    def _process(self, frame_id: int, image: np.ndarray, rec: FrameResult) -> None:
        rec.started = self.clock()
        t0 = self.clock()
        regions = self.provider(image)
        rec.detector_ms = (self.clock() - t0) * 1000.0
        hits: dict[int, _Entry] = {}
        misses: list[Region] = []
        sigs: dict[int, tuple[float, float, float]] = {}
        for r in regions:
            sigs[r.id] = crop_signature(image, r.bbox)
            hit = self.cache.lookup(frame_id, r.label, r.bbox, sigs[r.id]) if self.cache else None
            if hit is not None:
                hits[r.id] = hit
            else:
                misses.append(r)
        by_new_id: dict[int, Region] = {}
        report = None
        if misses:
            renum = [Region(i + 1, r.label, r.bbox) for i, r in enumerate(misses)]
            by_new_id = {n.id: o for n, o in zip(renum, misses)}
            t1 = self.clock()
            report = self.system.run(image, renum, self.aspects, with_caption=self.with_caption, budget_ms=self.frame_budget_ms)
            rec.mixture_ms = (self.clock() - t1) * 1000.0
            rec.report = report
        rec.cache_hits, rec.agent_regions = len(hits), len(misses)
        fresh = {by_new_id[rr.id].id: rr for rr in report.regions} if report else {}
        for r in regions:
            if r.id in hits:
                e = hits[r.id]
                rec.regions.append({"label": r.label, "bbox": r.bbox, "source": "cache", "attributes": e.attributes, "caption": e.caption})
            else:
                rr = fresh[r.id]
                attrs = {a: d["value"] for a, d in rr.attributes.items()}
                degraded = any(d["degraded"] for d in rr.attributes.values())
                rec.degraded = rec.degraded or degraded
                rec.regions.append({"label": r.label, "bbox": r.bbox, "source": "agents", "attributes": attrs, "caption": rr.caption,
                                    "degraded": degraded, "contested": any(d["contested"] for d in rr.attributes.values())})
                if self.cache is not None and not degraded and all(v is not None for v in attrs.values()):
                    self.cache.store(frame_id, r.label, r.bbox, sigs[r.id], attrs, rr.caption)  # degraded answers are NOT cached
        rec.finished = self.clock()

    # ---- reporting ----------------------------------------------------------------------------------------
    def summary(self, wall_s: float, cpu_s: float, slo_ms: Optional[float] = None) -> dict[str, Any]:
        done = [r for r in self.results if not r.dropped and r.finished is not None]
        lat = np.array([r.latency_ms for r in done]) if done else np.array([0.0])
        regions = sum(len(r.regions) for r in done)
        hits = sum(r.cache_hits for r in done)
        pct = lambda p: round(float(np.percentile(lat, p)), 1)
        return {
            "frames_offered": len(self.results), "frames_processed": len(done), "frames_dropped": sum(1 for r in self.results if r.dropped),
            "drop_rate": round(sum(1 for r in self.results if r.dropped) / max(len(self.results), 1), 3),
            "regions_seen": regions, "cache_hit_rate": round(hits / regions, 3) if regions else None,
            "frames_degraded": sum(1 for r in done if r.degraded),
            "end_to_end_latency_ms": {"p50": pct(50), "p95": pct(95), "max": round(float(lat.max()), 1)},
            "slo_ms": slo_ms, "slo_misses": None if slo_ms is None else int(sum(1 for r in done if r.latency_ms > slo_ms)),
            "detector_ms_mean": round(float(np.mean([r.detector_ms for r in done])), 1) if done else None,
            "mixture_ms_mean_when_run": round(float(np.mean([r.mixture_ms for r in done if r.agent_regions])), 1) if any(r.agent_regions for r in done) else 0.0,
            "agent_runs": sum(1 for r in done if r.agent_regions), "throughput_fps": round(len(done) / max(wall_s, 1e-9), 2),
            "cpu_s": round(cpu_s, 2), "wall_s": round(wall_s, 2), "cores_busy": round(cpu_s / max(wall_s, 1e-9), 2), "rss_mb": _rss_mb(),
        }


def run_stream(pipeline: RealtimePipeline, frames: Iterator[tuple[int, np.ndarray]], fps: float, slo_ms: Optional[float] = None) -> dict[str, Any]:
    """Feed frames at a fixed rate (like a camera), then wait for the worker and summarise."""
    period = 1.0 / fps
    pipeline.start()
    wall0, cpu0 = time.perf_counter(), time.process_time()
    next_t = wall0
    for frame_id, image in frames:
        pipeline.submit(frame_id, image)
        next_t += period
        time.sleep(max(0.0, next_t - time.perf_counter()))
    pipeline.drain()
    wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
    pipeline.stop()
    return pipeline.summary(wall, cpu, slo_ms)


def synthetic_stream(images: Sequence[np.ndarray], frames: int, switch_every: int = 0, noise: float = 3.0, seed: int = 0) -> Iterator[tuple[int, np.ndarray]]:
    """A stand-in for a camera: replay still images with sensor noise (and switch scene every N frames). Steady scenes are the
    best case for the temporal cache; real video will have motion and lighting change: measure on real footage before quoting."""
    rng = np.random.default_rng(seed)
    for i in range(frames):
        base = images[(i // switch_every) % len(images)] if switch_every else images[0]
        frame = np.clip(base.astype(np.int16) + rng.normal(0, noise, base.shape), 0, 255).astype(np.uint8) if noise else base.copy()
        yield i, frame
