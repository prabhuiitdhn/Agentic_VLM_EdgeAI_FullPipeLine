"""YOLOX decode (pure numpy) + an integration test against the REAL YOLOX model fetched by scripts/fetch_detector.py."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from edgevlm.core.config import PROJECT_ROOT, load_config
from edgevlm.core.errors import DetectorError
from edgevlm.detection.postprocess import _yolox_grids, decode_yolo
from edgevlm.detection.yolo_onnx import YoloOnnxDetector

SIZE = 416
ANCHORS = 3549  # 52*52 + 26*26 + 13*13


def test_yolox_grids_cover_all_three_heads():
    grid, stride = _yolox_grids(SIZE)
    assert grid.shape == (ANCHORS, 2) and stride.shape == (ANCHORS, 1)
    assert set(stride.ravel()) == {8.0, 16.0, 32.0}
    assert tuple(grid[0]) == (0, 0) and tuple(grid[1]) == (1, 0) and tuple(grid[52]) == (0, 1)  # row-major: x then y


def test_yolox_decode_applies_cell_offset_stride_and_exp_size():
    out = np.zeros((1, ANCHORS, 85), np.float32)
    k = 52 * 5 + 7            # stride-8 head, cell (x=7, y=5)
    out[0, k, :4] = [0.5, 0.25, np.log(4.0), np.log(2.0)]   # offsets inside the cell, log-sizes
    out[0, k, 4] = 0.8        # objectness
    out[0, k, 5 + 2] = 0.9    # class 2
    boxes, scores, ids = decode_yolo(out, 80, 0.25, "yolox", SIZE)
    assert len(boxes) == 1 and ids[0] == 2 and scores[0] == pytest.approx(0.72)
    cx, cy, w, h = (7 + 0.5) * 8, (5 + 0.25) * 8, 4 * 8, 2 * 8
    assert boxes[0] == pytest.approx([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def test_yolox_decode_rejects_mismatched_geometry_with_a_helpful_error():
    with pytest.raises(DetectorError, match="input_size"):
        decode_yolo(np.zeros((1, 8400, 85), np.float32), 80, 0.25, "yolox", SIZE)
    with pytest.raises(DetectorError, match="input size"):
        decode_yolo(np.zeros((1, ANCHORS, 85), np.float32), 80, 0.25, "yolox", None)


MODEL = PROJECT_ROOT / "models" / "detector" / "yolox_tiny.onnx"
IMAGES = Path(r"D:\innovation\Staff_VLM\inference_c++\input_images")


@pytest.mark.skipif(not MODEL.exists(), reason="run: python scripts/fetch_detector.py")
def test_real_yolox_runs_and_blank_image_has_no_detections():
    det = YoloOnnxDetector(load_config("configs/default.yaml"))
    assert det.input_size == 416 and len(det.labels) == 80
    assert det.detect(np.full((480, 640, 3), 128, np.uint8)) == []


@pytest.mark.skipif(not MODEL.exists() or not (IMAGES / "image_2.jpg").exists(), reason="needs the YOLOX model and your sample photos")
def test_real_yolox_finds_the_cars_and_the_pedestrian_in_your_photo():
    det = YoloOnnxDetector(load_config("configs/default.yaml"))
    image = cv2.imread(str(IMAGES / "image_2.jpg"))
    found = det.detect(image)
    labels = [d.label for d in found]
    assert labels.count("car") >= 2 and "person" in labels
    h, w = image.shape[:2]
    assert all(0 <= d.bbox.x1 < d.bbox.x2 <= w and 0 <= d.bbox.y1 < d.bbox.y2 <= h for d in found)  # boxes map back into the image
