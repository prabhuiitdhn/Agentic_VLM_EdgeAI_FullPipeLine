import numpy as np
import pytest

from edgevlm.core.errors import ModelFileError
from edgevlm.detection.yolo_onnx import YoloOnnxDetector
from edgevlm.runtime.ort_session import OrtSession


def test_missing_model_gives_actionable_error(config):
    config.detector.model_path = "does/not/exist.onnx"
    with pytest.raises(ModelFileError, match="doctor"):
        YoloOnnxDetector(config)


def test_detector_runs_real_onnx_and_dedupes(config):
    det = YoloOnnxDetector(config)
    found = det.detect(np.zeros((640, 640, 3), dtype=np.uint8))
    assert [d.label for d in found] == ["cup", "person"]  # duplicate cup removed by NMS, bottle < 0.25
    cup = found[0]
    assert (cup.bbox.x1, cup.bbox.y1, cup.bbox.x2, cup.bbox.y2) == pytest.approx((80, 80, 240, 240), abs=2)


def test_conf_threshold_and_class_filter(config):
    det = YoloOnnxDetector(config)
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    assert "bottle" in [d.label for d in det.detect(img, conf_threshold=0.10)]
    assert [d.label for d in det.detect(img, classes=["person"])] == ["person"]


def test_non_square_image_maps_back_to_original_pixels(config):
    det = YoloOnnxDetector(config)
    cup = det.detect(np.zeros((720, 1280, 3), dtype=np.uint8), classes=["cup"])[0]
    # scale 0.5, pad_y 140: model box (80..240) -> x 160..480, y clipped at 0 .. 200
    assert (cup.bbox.x1, cup.bbox.y1, cup.bbox.x2, cup.bbox.y2) == pytest.approx((160, 0, 480, 200), abs=3)


def test_session_provider_fallback_and_metadata(fake_model):
    from edgevlm.core.config import RuntimeConfig

    s = OrtSession(fake_model, RuntimeConfig(providers=["NonExistentProvider"]))
    assert s.providers == ["CPUExecutionProvider"]
    assert s.input_names == ["images"] and s.input_shape("images") == [1, 3, 640, 640]
