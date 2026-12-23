from pathlib import Path

import numpy as np
import pytest

from doubles import build_fake_yolov8
from edgevlm.core.config import AppConfig, load_config
from edgevlm.core.types import BBox, Detection


@pytest.fixture(scope="session")
def fake_model(tmp_path_factory) -> Path:
    return build_fake_yolov8(tmp_path_factory.mktemp("fake") / "fake_yolov8.onnx")


@pytest.fixture()
def config(fake_model) -> AppConfig:
    # the synthetic test graph imitates a YOLOv8 export, so say so explicitly (the product default is YOLOX)
    return load_config(None, {"detector": {"model_path": str(fake_model), "output_format": "yolov8",
                                           "preprocess": "rgb01", "input_size": 640}})


def det(label: str, score: float, box=(10, 10, 110, 110), class_id: int = 0) -> Detection:
    return Detection(BBox(*box), label, class_id, score)


@pytest.fixture()
def blank_image() -> np.ndarray:
    img = np.full((240, 320, 3), 180, dtype=np.uint8)
    img[10:110, 10:110] = (40, 40, 220)  # red patch under the default detection box
    return img
