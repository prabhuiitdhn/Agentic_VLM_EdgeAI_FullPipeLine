"""Detector backend that shells out to the C++ runtime (cpp/ -> edgevlm_detect[.exe]).

This is the "split runtime" idea: the hot path (detector) runs as a lean native binary,
Python keeps the cold path (VLM + agent). JSON on stdout is the contract between them.
Trade-off: process start + PNG round-trip per call. For production use a shared library
or a long-running server mode; here we optimise for clarity.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import cv2

from edgevlm.core.config import AppConfig
from edgevlm.core.errors import ConfigError, DetectorError
from edgevlm.core.interfaces import Detector
from edgevlm.core.registry import DETECTORS
from edgevlm.core.types import BBox, Detection, Image
from edgevlm.detection.yolo_onnx import load_labels
from edgevlm.runtime.profiler import Profiler


class CppCliDetector(Detector):
    name = "cpp_cli"

    def __init__(self, config: AppConfig, profiler: Optional[Profiler] = None) -> None:
        cfg = config.detector
        if not cfg.cpp_executable:
            raise ConfigError("detector.cpp_executable must point to the built edgevlm_detect binary.")
        self._exe = config.resolve(cfg.cpp_executable)
        if not self._exe.exists():
            raise ConfigError(f"C++ detector binary not found: {self._exe}. Build it first (see cpp/README.md).")
        self._model = config.resolve(cfg.model_path)
        labels_path = config.resolve(cfg.labels_path) if cfg.labels_path else None
        self._labels_path = labels_path
        self._labels = load_labels(labels_path)
        self._cfg = cfg
        self._profiler = profiler or Profiler()

    @property
    def labels(self) -> Sequence[str]:
        return self._labels

    def detect(
        self,
        image: Image,
        conf_threshold: Optional[float] = None,
        classes: Optional[Sequence[str]] = None,
    ) -> list[Detection]:
        conf = self._cfg.conf_threshold if conf_threshold is None else conf_threshold
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "frame.png"
            cv2.imwrite(str(img_path), image)
            cmd = [
                str(self._exe), "--model", str(self._model), "--image", str(img_path),
                "--conf", str(conf), "--iou", str(self._cfg.iou_threshold),
                "--max-det", str(self._cfg.max_detections), "--num-classes", str(len(self._labels)),
            ]
            with self._profiler.stage("det.cpp_cli"):
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise DetectorError(f"C++ detector failed ({proc.returncode}): {proc.stderr.strip()}")
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise DetectorError(f"C++ detector returned invalid JSON: {proc.stdout[:200]!r}") from exc
        result = []
        for item in payload.get("detections", []):
            cid = int(item["class_id"])
            if cid >= len(self._labels):
                continue
            label = self._labels[cid]
            if classes is not None and label not in classes:
                continue
            result.append(Detection(BBox(*item["bbox"]), label, cid, float(item["score"])))
        return result


@DETECTORS.register("cpp_cli")
def _build(config: AppConfig, profiler: Optional[Profiler] = None, **_) -> Detector:
    return CppCliDetector(config, profiler)
