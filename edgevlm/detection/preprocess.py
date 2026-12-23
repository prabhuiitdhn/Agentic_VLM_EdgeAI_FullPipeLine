"""Letterbox pre-processing (pure numpy/OpenCV, no ONNX) and its exact inverse.

Letterbox = resize keeping aspect ratio, then pad to a square. The C++ runtime
(cpp/include/edgevlm/letterbox.hpp) implements the same math; keep them in sync.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PAD_VALUE = 114


@dataclass(frozen=True)
class LetterboxInfo:
    scale: float
    pad_x: float
    pad_y: float
    orig_w: int
    orig_h: int
    size: int


def letterbox(image_bgr: np.ndarray, size: int) -> tuple[np.ndarray, LetterboxInfo]:
    h, w = image_bgr.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    pad_x, pad_y = (size - new_w) / 2.0, (size - new_h) / 2.0
    left, top = int(round(pad_x - 0.1)), int(round(pad_y - 0.1))
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, LetterboxInfo(scale, float(left), float(top), w, h, size)


def to_nchw(image_bgr: np.ndarray, mode: str = "rgb01") -> np.ndarray:
    """HWC uint8 BGR -> NCHW float32 in the layout the model was trained with.

    rgb01  : RGB, scaled to [0,1]      (Ultralytics YOLOv5/v8/v11 exports)
    bgr255 : BGR, raw 0..255 values    (YOLOX: no scaling, no channel swap)
    """
    if mode == "bgr255":
        chw = np.transpose(image_bgr, (2, 0, 1)).astype(np.float32)
    elif mode == "rgb01":
        chw = np.transpose(image_bgr[:, :, ::-1], (2, 0, 1)).astype(np.float32) / 255.0
    else:
        raise ValueError(f"unknown preprocess mode '{mode}'")
    return np.ascontiguousarray(chw[None])


def unletterbox(boxes_xyxy: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    """Map boxes from model-input pixels back to original-image pixels (and clip)."""
    out = boxes_xyxy.astype(np.float32).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - info.pad_x) / info.scale
    out[:, [1, 3]] = (out[:, [1, 3]] - info.pad_y) / info.scale
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, info.orig_w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, info.orig_h)
    return out
