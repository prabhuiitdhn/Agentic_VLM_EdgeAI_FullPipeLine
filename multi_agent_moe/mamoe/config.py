"""Typed configuration (pydantic, extra='forbid' so typos fail loudly)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]  # multi_agent_moe/


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RoutingConfig(_Strict):
    mode: str = "topk"                       # "topk" | "dense" | "single:<expert name>"
    k: int = Field(2, ge=1)                  # experts awarded per job in topk mode (sparse gating)
    cost_lambda: float = Field(0.3, ge=0)    # gate score = competence / (1 + lambda * cost_in_seconds)


class AggregationConfig(_Strict):
    accept_agreement: float = Field(0.6, ge=0, le=1)   # opening claims agree enough to skip the debate
    min_confidence: float = Field(0.45, ge=0, le=1)    # weighted mean confidence needed to skip the debate
    max_debate_rounds: int = Field(2, ge=0, le=3)      # 0 = no debate (weighted vote); 2 = up to two exchanges (2nd = fresh evidence)
    stubbornness: float = Field(0.5, ge=0, le=1)       # how much an agent keeps its own belief when it hears a peer (0 = adopts pool)
    escalate_on_stalemate: bool = True                 # bring ONE extra agent as juror if two agents cannot agree
    min_debate_budget_ms: float = Field(400.0, ge=0)   # under a latency budget: skip the debate if less than this remains


class ReliabilityConfig(_Strict):
    strength: float = Field(4.0, ge=0)       # prior strength (pseudo-observations); 1e9 = frozen gate


class ExpertConfig(_Strict):
    name: str
    kind: Literal["vlm", "pixel", "geometry"]
    vision_variant: str = ""
    embed_variant: str = ""
    decoder_variant: str = ""
    style: Literal["standard", "alt"] = "standard"
    padding: float = Field(0.0, ge=0, le=0.5)


class DatasetConfig(_Strict):
    """Real open-source data for the evaluation (no synthetic shapes). Sources are explicit and switchable."""
    source: Literal["coco_captions", "local_folder", "huggingface"] = "coco_captions"
    allow_huggingface: bool = False          # huggingface.co is NEVER contacted unless this is true AND source == "huggingface"
    cache_dir: str = ""                      # big downloads + images; "" = env MAMOE_DATA_CACHE, else ~/mamoe_data_cache (outside the repository)
    sample_file: str = "data/coco_sample/sample.json"   # the small labelled sample (json only; images stay in cache_dir)
    local_folder: str = "data/input_image_reference"   # source == "local_folder": your own images (no labels: behaviour only)
    n_samples: int = Field(100, ge=1)
    seed: int = 0
    categories: list[str] = ["car", "bus", "truck", "motorcycle", "bicycle", "boat", "airplane", "train"]
    min_box_px: int = Field(48, ge=8)        # skip tiny objects: a 256M VLM cannot judge colour from a handful of pixels
    min_caption_votes: int = Field(2, ge=1)  # of the 5 human captions, at least this many must name the SAME colour for the object's noun
    coco_annotations_url: str = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    coco_image_url: str = "http://images.cocodataset.org/val2017/{file_name}"


class SystemConfig(_Strict):
    vlm_model_dir: str = ""                  # "" = auto-detect (see adapters.VLM_DIR_CANDIDATES)
    dataset: DatasetConfig = DatasetConfig()
    intra_op_threads: int = Field(0, ge=0)   # ONNX Runtime threads per session; 0 = let ORT decide (measured: very CPU-hungry)
    pixel_quality_aware: bool = True         # input-conditioned gate: the pixel expert's competence drops in dark / low-contrast scenes
    latency_budget_ms: Optional[float] = Field(None, gt=0)  # per-run deadline: agents degrade (fewer experts, no debate) instead of overrunning
    routing: RoutingConfig = RoutingConfig()
    aggregation: AggregationConfig = AggregationConfig()
    reliability: ReliabilityConfig = ReliabilityConfig()
    experts: list[ExpertConfig] = []
    max_messages: int = 4000


def _deep_update(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: Optional[str | Path] = None, overrides: Optional[dict[str, Any]] = None) -> SystemConfig:
    data: dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = ROOT / p
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if overrides:
        _deep_update(data, overrides)
    return SystemConfig(**data)
