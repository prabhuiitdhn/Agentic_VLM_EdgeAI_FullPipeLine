"""Closed-vocabulary YOLO detector running on ONNX Runtime.

Pipeline: letterbox -> NCHW float -> ORT -> decode -> per-class NMS -> map back to the image.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from edgevlm.core.config import AppConfig
from edgevlm.core.errors import ConfigError
from edgevlm.core.interfaces import Detector
from edgevlm.core.registry import DETECTORS
from edgevlm.core.types import BBox, Detection, Image
from edgevlm.detection.coco import COCO80
from edgevlm.detection.postprocess import batched_nms, decode_yolo
from edgevlm.detection.preprocess import letterbox, to_nchw, unletterbox
from edgevlm.runtime.ort_session import OrtSession
from edgevlm.runtime.profiler import Profiler


def load_labels(labels_path: Optional[Path]) -> list[str]:
    if labels_path is None:
        return list(COCO80)
    if not labels_path.exists():
        raise ConfigError(f"Labels file not found: {labels_path} (one class name per line)")
    return [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]


class YoloOnnxDetector(Detector):
    name = "yolo_onnx"

    def __init__(self, config: AppConfig, profiler: Optional[Profiler] = None) -> None:
        self._cfg = config.detector
        self._profiler = profiler or Profiler()
        labels_path = config.resolve(self._cfg.labels_path) if self._cfg.labels_path else None
        self._labels = load_labels(labels_path)
        self._session = OrtSession(
            config.resolve(self._cfg.model_path), config.runtime, name="detector", profiler=self._profiler
        )
        self._input_name = self._session.input_names[0]
        shape = self._session.input_shape(self._input_name)
        static = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else None
        self._size = int(static or self._cfg.input_size)

    @property
    def labels(self) -> Sequence[str]:
        return self._labels

    @property
    def input_size(self) -> int:
        return self._size

    def warmup(self) -> None:
        self.detect(np.zeros((self._size, self._size, 3), dtype=np.uint8))

    def detect(
        self,
        image: Image,
        conf_threshold: Optional[float] = None,
        classes: Optional[Sequence[str]] = None,
    ) -> list[Detection]:
        conf = self._cfg.conf_threshold if conf_threshold is None else conf_threshold
        with self._profiler.stage("det.preprocess"):
            boxed, info = letterbox(image, self._size)
            tensor = to_nchw(boxed, self._cfg.preprocess)
        raw = self._session.run({self._input_name: tensor})[0]
        with self._profiler.stage("det.postprocess"):
            boxes, scores, class_ids = decode_yolo(raw, len(self._labels), conf, self._cfg.output_format, self._size)
            if classes is not None:
                wanted = {self._labels.index(c) for c in classes if c in self._labels}
                mask = np.isin(class_ids, list(wanted))
                boxes, scores, class_ids = boxes[mask], scores[mask], class_ids[mask]
            keep = batched_nms(boxes, scores, class_ids, self._cfg.iou_threshold)[: self._cfg.max_detections]
            boxes = unletterbox(boxes[keep], info) if keep.size else boxes[keep]
            scores, class_ids = scores[keep], class_ids[keep]
        return [
            Detection(BBox(*map(float, b)), self._labels[int(c)], int(c), float(s))
            for b, s, c in zip(boxes, scores, class_ids)
            if int(c) < len(self._labels)
        ]

    def close(self) -> None:
        self._session = None  # drop the native session


@DETECTORS.register("yolo_onnx")
def _build(config: AppConfig, profiler: Optional[Profiler] = None, **_) -> Detector:
    return YoloOnnxDetector(config, profiler)
