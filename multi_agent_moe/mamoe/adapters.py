"""The ONLY module that imports the sibling `edgevlm` project (read-only reuse of its tested ONNX VLM runner).

Everything else in mamoe is plain Python + numpy + OpenCV, so the multi-agent concepts stay readable and standalone.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

_PARENT = Path(__file__).resolve().parents[2]  # .../FDE_agenticVLM
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

VLM_DIR = _PARENT / "models" / "vlm" / "SmolVLM-256M-Instruct"  # inside this repository; nothing is downloaded at run time


def find_vlm_dir(configured: str = "") -> Path:
    """Configured path if given, else the project's own models/vlm folder."""
    for c in ([Path(configured)] if configured else []) + [VLM_DIR]:
        if (c / "onnx" / "decoder_model_merged.onnx").exists():
            return c
    raise FileNotFoundError(f"SmolVLM ONNX folder not found at {VLM_DIR}. Put the model files there (see models/README.md) "
                            "or set `vlm_model_dir` in configs/default.yaml.")


def load_vlm(model_dir: Path, vision: str = "", embed: str = "", decoder: str = "", threads: int = 0) -> tuple[Any, Any]:
    """Build an edgevlm SmolVlmOnnx with per-part precision variants. Returns (vlm, profiler). threads=0: ONNX Runtime decides."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from edgevlm.core.config import load_config
        from edgevlm.runtime.profiler import Profiler
        from edgevlm.vlm.smolvlm_onnx import SmolVlmOnnx

        profiler = Profiler()
        cfg = load_config(None, {"vlm": {"model_dir": str(model_dir), "variant": "", "vision_variant": vision,
                                         "embed_variant": embed, "decoder_variant": decoder},
                                 "runtime": {"intra_op_threads": threads}})
        return SmolVlmOnnx(cfg, profiler), profiler


_DETECTOR: Any = None


def load_detector(threads: int = 0) -> Any:
    """The real YOLOX detector configured in the sibling project's configs/default.yaml (models/detector/yolox_tiny.onnx)."""
    global _DETECTOR
    if _DETECTOR is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from edgevlm.core.config import load_config
            from edgevlm.detection.yolo_onnx import YoloOnnxDetector

            _DETECTOR = YoloOnnxDetector(load_config(_PARENT / "configs" / "default.yaml", {"runtime": {"intra_op_threads": threads}}))
    return _DETECTOR
