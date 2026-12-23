"""Typed configuration (pydantic) loaded from YAML.

Why pydantic: typos and wrong types fail at start-up with a clear message, not 3 minutes
into a run. Relative paths in the YAML are resolved against the project root.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from edgevlm.core.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RuntimeConfig(_Strict):
    """ONNX Runtime knobs. These are the main levers on a tiny device."""

    providers: list[str] = ["CPUExecutionProvider"]
    intra_op_threads: int = Field(0, ge=0, description="0 = let ORT decide")
    inter_op_threads: int = Field(1, ge=0)
    graph_optimization: Literal["all", "extended", "basic", "none"] = "all"
    enable_mem_pattern: bool = True


class DetectorConfig(_Strict):
    backend: str = "yolo_onnx"
    model_path: str = "models/detector/yolox_tiny.onnx"
    labels_path: Optional[str] = None  # None -> COCO-80
    input_size: int = 416  # used only if the ONNX input shape is dynamic
    conf_threshold: float = Field(0.25, ge=0, le=1)
    iou_threshold: float = Field(0.45, ge=0, le=1)
    max_detections: int = 100
    output_format: Literal["auto", "yolov8", "yolov5", "nms_free", "yolox"] = "yolox"
    preprocess: Literal["rgb01", "bgr255"] = "bgr255"  # YOLOX = bgr255; Ultralytics YOLOv5/v8 = rgb01
    cpp_executable: Optional[str] = None  # for backend: cpp_cli


class VLMConfig(_Strict):
    backend: str = "smolvlm_onnx"
    model_dir: str = "models/vlm/SmolVLM-256M-Instruct"  # inside this project (resolved against the project root)
    # Suffix of the ONNX files inside <model_dir>/onnx/: "", "_fp16", "_int8", "_q4", "_q4f16", "_bnb4", ...
    # `variant` applies to all three parts; the *_variant fields override one part.
    # On the CPU provider the int8/fp16 VISION encoders do not run (ConvInteger / fp16 ops), q4 does.
    variant: str = ""
    vision_variant: Optional[str] = None
    embed_variant: Optional[str] = None
    decoder_variant: Optional[str] = None
    max_new_tokens: int = 96
    image_splitting: bool = False  # False = far fewer image tokens = much faster on edge
    cache_image_features: bool = True  # reuse vision-encoder output when the same image is asked again


class AgentConfig(_Strict):
    planner: Literal["rule", "llm"] = "rule"
    max_steps: int = 12
    max_vlm_calls: int = 6  # budget counted in OBJECTS sent to the VLM (each object = several short questions)
    time_budget_ms: Optional[float] = None
    top_k: int = 3
    min_box_area_px: int = 24 * 24
    crop_padding: float = 0.0  # measured: padding pulls neighbours into the crop and captions describe the scene (docs 06, F7)
    retry_conf_floor: float = 0.10
    tile_size: int = 640
    tile_overlap: float = 0.2
    vlm_verify: bool = False  # ask the VLM "is this a <label>?" (soft signal only; see docs 06)


class CacheConfig(_Strict):
    enabled: bool = True
    hash_distance: int = 6  # max Hamming distance between 64-bit dHashes to call two crops "same"
    max_entries: int = 256
    refresh_every_n_frames: int = 30


class AppConfig(_Strict):
    runtime: RuntimeConfig = RuntimeConfig()
    detector: DetectorConfig = DetectorConfig()
    vlm: VLMConfig = VLMConfig()
    agent: AgentConfig = AgentConfig()
    cache: CacheConfig = CacheConfig()
    output_dir: str = "outputs"

    def resolve(self, path: str | Path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p


def _deep_update(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> AppConfig:
    """Load YAML (or defaults), apply nested `overrides`, validate."""
    data: dict[str, Any] = {}
    if path is not None:
        cfg_path = Path(path)
        if not cfg_path.is_absolute() and not cfg_path.exists():
            cfg_path = PROJECT_ROOT / cfg_path
        if not cfg_path.exists():
            raise ConfigError(f"Config file not found: {cfg_path}")
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if overrides:
        _deep_update(data, overrides)
    try:
        return AppConfig(**data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration:\n{exc}") from exc
