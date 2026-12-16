import numpy as np
import pytest

from edgevlm.core.errors import DetectorError
from edgevlm.detection.postprocess import batched_nms, decode_yolo, nms
from edgevlm.detection.preprocess import letterbox, unletterbox


def test_nms_removes_overlap_keeps_best():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.6, 0.9, 0.8], dtype=np.float32)
    assert list(nms(boxes, scores, 0.5)) == [1, 2]


def test_batched_nms_does_not_suppress_across_classes():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    assert len(batched_nms(boxes, scores, np.array([0, 1]), 0.5)) == 2
    assert len(batched_nms(boxes, scores, np.array([3, 3]), 0.5)) == 1


def _v8(nc=80, n=50):
    out = np.zeros((1, 4 + nc, n), dtype=np.float32)
    out[0, :4, 3] = [100, 120, 40, 60]  # cx, cy, w, h
    out[0, 4 + 7, 3] = 0.8
    return out


def test_decode_yolov8_channels_first_and_last_agree():
    out = _v8()
    for arr in (out, np.transpose(out, (0, 2, 1))):
        boxes, scores, ids = decode_yolo(arr, 80, 0.25)
        assert boxes.shape == (1, 4) and ids[0] == 7 and scores[0] == pytest.approx(0.8)
        assert boxes[0] == pytest.approx([80, 90, 120, 150])


def test_decode_yolov5_multiplies_objectness():
    out = np.zeros((1, 30, 85), dtype=np.float32)
    out[0, 2, :4] = [50, 50, 20, 20]
    out[0, 2, 4] = 0.5  # objectness
    out[0, 2, 5 + 3] = 0.9
    boxes, scores, ids = decode_yolo(out, 80, 0.25)
    assert ids[0] == 3 and scores[0] == pytest.approx(0.45)


def test_decode_nms_free_layout():
    out = np.array([[[10, 10, 50, 50, 0.9, 2], [0, 0, 5, 5, 0.1, 1]]], dtype=np.float32)
    boxes, scores, ids = decode_yolo(out, 80, 0.25)
    assert len(boxes) == 1 and ids[0] == 2


def test_decode_label_count_mismatch_has_helpful_error():
    with pytest.raises(DetectorError, match="labels_path"):
        decode_yolo(_v8(nc=80), 20, 0.25)


@pytest.mark.parametrize("w,h", [(1280, 720), (300, 900), (640, 640)])
def test_letterbox_roundtrip(w, h):
    image = np.zeros((h, w, 3), dtype=np.uint8)
    boxed, info = letterbox(image, 640)
    assert boxed.shape == (640, 640, 3)
    original = np.array([[w * 0.25, h * 0.25, w * 0.75, h * 0.5]], dtype=np.float32)
    in_model = original.copy()
    in_model[:, [0, 2]] = in_model[:, [0, 2]] * info.scale + info.pad_x
    in_model[:, [1, 3]] = in_model[:, [1, 3]] * info.scale + info.pad_y
    assert unletterbox(in_model, info) == pytest.approx(original, abs=1.5)
