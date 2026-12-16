"""TEST-ONLY helpers. Nothing here is imported by the product code.

* MockDetector / MockVLM  - scripted stand-ins so agent LOGIC can be unit-tested deterministically.
* build_fake_yolov8       - a synthetic ONNX graph with YOLOv8's output layout, to unit-test the
                            real ONNX Runtime + decode + NMS path without needing real weights.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from edgevlm.core.interfaces import VLM, Detector
from edgevlm.core.types import Detection, Image
from edgevlm.detection.coco import COCO80

# ------------------------------------------------------------------------------ detector double
Script = Union[Sequence[Detection], Callable[[Image, float], Sequence[Detection]]]


class MockDetector(Detector):
    name = "mock"

    def __init__(self, labels: Sequence[str], script: Script, default_conf: float = 0.25) -> None:
        self._labels = list(labels)
        self._script = script
        self._default_conf = default_conf
        self.calls: list[float] = []  # confidence threshold used on each call

    @property
    def labels(self) -> Sequence[str]:
        return self._labels

    def detect(self, image: Image, conf_threshold: Optional[float] = None,
               classes: Optional[Sequence[str]] = None) -> list[Detection]:
        conf = self._default_conf if conf_threshold is None else conf_threshold
        self.calls.append(conf)
        items = self._script(image, conf) if callable(self._script) else self._script
        out = [d for d in items if d.score >= conf and (classes is None or d.label in classes)]
        return sorted(out, key=lambda d: d.score, reverse=True)


# ------------------------------------------------------------------------------------ VLM double
_PALETTE = {
    "red": (220, 40, 40), "green": (60, 180, 60), "blue": (40, 80, 220), "yellow": (230, 220, 50),
    "white": (240, 240, 240), "black": (20, 20, 20), "gray": (128, 128, 128),
}


def dominant_colour_name(image_bgr: Image) -> str:
    h, w = image_bgr.shape[:2]
    centre = image_bgr[h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4)]
    b, g, r = centre.reshape(-1, 3).mean(axis=0)
    rgb = np.array([r, g, b])
    return min(_PALETTE, key=lambda n: float(np.linalg.norm(rgb - np.array(_PALETTE[n]))))


class MockVLM(VLM):
    """Answers the SHORT questions the agent asks (see edgevlm/vlm/prompts.py), grounded in pixel colour."""

    name = "mock"

    def __init__(self, bad_captions: int = 0, verify_answer: str = "Yes.",
                 text_replies: Optional[Sequence[str]] = None) -> None:
        self._bad_captions = bad_captions  # first N caption calls return a useless one-word caption
        self._verify_answer = verify_answer
        self._text_replies = list(text_replies or [])
        self.image_calls = 0
        self.text_calls = 0
        self.prompts: list[str] = []

    def describe(self, image: Image, prompt: str, max_new_tokens: int = 96) -> str:
        self.image_calls += 1
        self.prompts.append(prompt)
        colour = dominant_colour_name(image)
        if prompt.startswith("Describe this image in one sentence"):
            if self._bad_captions > 0:
                self._bad_captions -= 1
                return "Person."
            return f"A {colour} object on a plain background."
        strict = re.match(r"Describe the (.+?) in this image", prompt)
        if strict:
            return f"A {colour} {strict.group(1)} on a plain background."
        if prompt.startswith("Is this a"):
            return self._verify_answer
        if "main color" in prompt:
            return colour.capitalize() + "."
        if "condition" in prompt:
            return "Good."
        if "text is written" in prompt:
            return "None."
        if "not visible" in prompt:
            return f"The picture is mostly {colour}; I cannot confirm the requested object."
        return "Unknown."

    def generate_text(self, prompt: str, max_new_tokens: int = 96) -> str:
        self.text_calls += 1
        self.prompts.append(prompt)
        return self._text_replies.pop(0) if self._text_replies else "0"


# ------------------------------------------------------------------- synthetic YOLOv8-style ONNX
NUM_ANCHORS = 8400
# (class, score, cx, cy, w, h) in 640x640 model-input pixels
SCRIPT = [
    ("cup", 0.90, 160, 160, 160, 160),
    ("cup", 0.60, 165, 165, 160, 160),  # duplicate -> must be removed by NMS
    ("person", 0.85, 480, 440, 200, 240),
    ("bottle", 0.15, 320, 90, 70, 150),  # below the default confidence 0.25
]


def build_fake_yolov8(path: Path) -> Path:
    out = np.zeros((1, 4 + len(COCO80), NUM_ANCHORS), dtype=np.float32)
    for k, (name, score, cx, cy, w, h) in enumerate(SCRIPT):
        out[0, 0:4, 10 + k] = [cx, cy, w, h]
        out[0, 4 + COCO80.index(name), 10 + k] = score
    images = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    output = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + len(COCO80), NUM_ANCHORS])
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=0),
        helper.make_node("Mul", ["mean", "zero"], ["zeroed"]),
        helper.make_node("Add", ["const_out", "zeroed"], ["output0"]),
    ]
    graph = helper.make_graph(nodes, "fake_yolov8", [images], [output], initializer=[
        numpy_helper.from_array(out, "const_out"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero"),
    ])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path
