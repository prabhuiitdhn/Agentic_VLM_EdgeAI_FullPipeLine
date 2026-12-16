"""Integration tests against YOUR real SmolVLM-256M ONNX files (skipped automatically if absent).

The detector is a scripted test double here only because no detector weights are on disk;
the VLM, the ONNX Runtime generation loop, the processor and the agent are all real.
"""
import warnings
from pathlib import Path

import numpy as np
import pytest

from doubles import MockDetector
from conftest import det
from edgevlm.core.config import load_config
from edgevlm.detection.coco import COCO80
from edgevlm.pipeline.factory import build_app

MODEL_DIR = Path("D:/innovation/Staff_VLM/inference_c++/models/SmolVLM-256M-Instruct")
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "onnx" / "decoder_model_merged.onnx").exists(),
                                reason="real SmolVLM files not found")


@pytest.fixture(scope="module")
def scene():
    import cv2

    img = np.full((480, 640, 3), 210, np.uint8)
    cv2.rectangle(img, (60, 80), (300, 360), (40, 40, 220), -1)  # red square (BGR)
    cv2.circle(img, (470, 240), 90, (200, 90, 30), -1)  # blue circle
    return img


@pytest.fixture(scope="module")
def app():
    warnings.simplefilter("ignore")
    cfg = load_config("configs/default.yaml", {"cache": {"enabled": False}})
    detector = MockDetector(COCO80, [det("cup", 0.9, (60, 80, 300, 360), 41), det("sports ball", 0.8, (380, 150, 560, 330), 32)])
    with build_app(cfg, detector=detector) as built:
        yield built


def test_real_vlm_answers_colour_questions(app, scene):
    red_crop = scene[60:380, 40:320]
    assert "red" in app.vlm.describe(red_crop, "What is the main color of this object? Answer in one word.", 6).lower()
    blue_crop = scene[130:350, 370:570]
    assert "blue" in app.vlm.describe(blue_crop, "What is the main color of this object? Answer in one word.", 6).lower()


def test_real_vlm_vision_encoder_runs_once_for_many_questions(app, scene):
    app.profiler.reset()
    crop = scene[60:380, 40:320]
    for q in ("What is the main color? One word.", "What is the shape? One word.", "Describe this image in one sentence."):
        app.vlm.describe(crop, q, 12)
    assert len(app.profiler.summary()["stages"]["vlm.vision"].keys()) and app.profiler.summary()["stages"]["vlm.vision"]["count"] == 1
    assert app.profiler.counter("vlm.vision_cache_hits") == 2


def test_real_agent_end_to_end_describes_objects(app, scene):
    report = app.agent.run("find the cup and the ball and describe their color", scene)
    colours = {d.detection.label: d.attributes["color"].lower() for d in report.descriptions}
    assert "red" in colours["cup"] and "blue" in colours["sports ball"]
    assert report.metrics["vlm_calls"] == 2 and all(d.valid for d in report.descriptions)
