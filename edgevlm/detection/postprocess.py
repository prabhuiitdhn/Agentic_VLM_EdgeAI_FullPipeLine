"""YOLO output decoding + NMS in pure numpy (the same algorithm lives in C++: postprocess.hpp).

Supported raw output layouts (batch size 1):
  yolov8/v11 : (1, 4+nc, N)  or (1, N, 4+nc)   -> cx,cy,w,h + class scores (no objectness)
  yolov5     : (1, N, 5+nc)                    -> cx,cy,w,h,objectness + class scores
  nms_free   : (1, M, 6)                       -> x1,y1,x2,y2,score,class (end-to-end exports)
"""
from __future__ import annotations

import numpy as np

from edgevlm.core.errors import DetectorError


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS. boxes: (N,4) xyxy. Returns kept indices sorted by score desc."""
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[i], x1[rest])
        iy1 = np.maximum(y1[i], y1[rest])
        ix2 = np.minimum(x2[i], x2[rest])
        iy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def batched_nms(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """Per-class NMS using the 'offset boxes by class' trick (one NMS call, no cross-class kills)."""
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)
    offset = class_ids.astype(np.float32)[:, None] * (boxes.max() + 1.0)
    return nms(boxes + offset, scores, iou_threshold)


def _xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    out = np.empty_like(xywh)
    out[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    out[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    out[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    out[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
    return out


def _to_rows(output: np.ndarray, num_classes: int) -> np.ndarray:
    """Return a 2-D (N, C) array whatever the export's axis order was."""
    arr = np.squeeze(output, axis=0) if output.ndim == 3 else output
    if arr.ndim != 2:
        raise DetectorError(f"Unexpected detector output shape {output.shape}")
    rows, cols = arr.shape
    channel_candidates = {4 + num_classes, 5 + num_classes, 6}
    if rows in channel_candidates and cols not in channel_candidates:
        arr = arr.T  # (C, N) -> (N, C)
    elif rows in channel_candidates and cols in channel_candidates:
        arr = arr.T if rows < cols else arr
    elif cols not in channel_candidates and rows < cols:
        arr = arr.T
    return arr


def _yolox_grids(size: int, strides: tuple[int, ...] = (8, 16, 32)) -> tuple[np.ndarray, np.ndarray]:
    """Cell offsets and strides of YOLOX's three detection heads, flattened in the same order as the model output."""
    grids, strd = [], []
    for s in strides:
        n = size // s
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        g = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(g)
        strd.append(np.full((g.shape[0], 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strd).astype(np.float32)


def decode_yolox(output: np.ndarray, num_classes: int, conf_threshold: float, input_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """YOLOX raw output (1, N, 5+nc): xy are offsets inside a grid cell and wh are log-scales, so
    centre = (xy + cell) * stride and size = exp(wh) * stride; score = objectness * class score."""
    arr = np.squeeze(output, axis=0).astype(np.float32, copy=False)
    grid, stride = _yolox_grids(input_size)
    if arr.shape[0] != grid.shape[0] or arr.shape[1] != 5 + num_classes:
        raise DetectorError(
            f"YOLOX output {arr.shape} does not match input size {input_size} (expected {grid.shape[0]} anchors) and "
            f"{num_classes} classes (expected {5 + num_classes} channels). Check detector.input_size and labels_path.")
    xy = (arr[:, :2] + grid) * stride
    wh = np.exp(arr[:, 2:4]) * stride
    cls_scores = arr[:, 5:]
    class_ids = cls_scores.argmax(axis=1)
    scores = arr[:, 4] * cls_scores[np.arange(arr.shape[0]), class_ids]
    keep = scores >= conf_threshold
    boxes = _xywh_to_xyxy(np.concatenate([xy[keep], wh[keep]], axis=1))
    return boxes, scores[keep], class_ids[keep]


def decode_yolo(
    output: np.ndarray,
    num_classes: int,
    conf_threshold: float,
    output_format: str = "auto",
    input_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (boxes_xyxy [K,4] in model-input pixels, scores [K], class_ids [K]) above threshold."""
    if output_format == "yolox":
        if input_size is None:
            raise DetectorError("output_format 'yolox' needs the model input size to rebuild the grid.")
        return decode_yolox(output, num_classes, conf_threshold, input_size)
    arr = _to_rows(output, num_classes).astype(np.float32, copy=False)
    channels = arr.shape[1]

    fmt = output_format
    if fmt == "auto":
        if channels == 4 + num_classes:
            fmt = "yolov8"
        elif channels == 5 + num_classes:
            fmt = "yolov5"
        elif channels == 6:
            fmt = "nms_free"
        else:
            raise DetectorError(
                f"Cannot infer YOLO layout: {channels} channels but the label list has {num_classes} "
                f"classes (expected {4 + num_classes}, {5 + num_classes} or 6). "
                f"Check detector.labels_path or set detector.output_format."
            )

    if fmt == "nms_free":
        keep = arr[:, 4] >= conf_threshold
        sel = arr[keep]
        return sel[:, :4], sel[:, 4], sel[:, 5].astype(np.int64)

    if fmt == "yolov8":
        cls_scores = arr[:, 4:]
        obj = None
    elif fmt == "yolov5":
        cls_scores = arr[:, 5:]
        obj = arr[:, 4]
    else:
        raise DetectorError(f"Unknown output_format '{fmt}'")

    if cls_scores.shape[1] != num_classes:
        raise DetectorError(
            f"Model has {cls_scores.shape[1]} classes but {num_classes} labels were provided."
        )
    class_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]
    if obj is not None:
        scores = scores * obj
    keep = scores >= conf_threshold
    boxes = _xywh_to_xyxy(arr[keep, :4])
    return boxes, scores[keep], class_ids[keep]
