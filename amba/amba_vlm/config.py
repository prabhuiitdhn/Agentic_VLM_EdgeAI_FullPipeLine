"""Deployment configuration for the Amba CV board (Python port of vlm_amba_cfg.h + the VLM_FLEXIBIN_* environment overrides).

EVERYTHING that depends on your board, SDK or compiled flexibins lives here or in the YAML file, never in the code:
  * where the SDK is installed             -> sdk.root (or env AMBA_SDK_ROOT)
  * what the SDK's Python binding is called -> sdk.python_module / class_name / api.* / cfg_fields.*
  * where the compiled flexibins are        -> paths.*  (or env VLM_FLEXIBIN_VISION / _EMBED / _DECODER, VLM_TOKENIZER_JSON)
  * how the flexibins were compiled         -> geometry.*, dtypes.*, tensors.*

Precedence for paths (same as the C++ wrapper): environment variable > set_paths() > YAML file > built-in default.
Unknown keys are rejected so a typo fails at start-up instead of silently using a default.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ----------------------------------------------------------------------------------------------------- SDK binding
class ApiNames(_Strict):
    """Names of the SDK calls. Defaults mirror the C++ wrapper (afi::AmbaFlexi). Change them to match your Python binding."""
    init: str = "AmbaFlexiInit"
    run: str = "AmbaFlexiRun"
    get_input: str = "AmbaFlexiGetNnInputBufInfo"    # (batch_index, tensor_index) -> memory block
    get_output: str = "AmbaFlexiGetNnOutputBufInfo"   # (batch_index, tensor_index) -> memory block
    buffer_attr: str = "pBuffer"                      # attribute of the memory block that holds the data pointer / buffer
    cache_clean_before_run: str = ""                  # OPTIONAL: SDK call that flushes CPU caches of the input CMA buffers (leave empty if not needed)
    cache_invalidate_after_run: str = ""              # OPTIONAL: SDK call that invalidates CPU caches of the output CMA buffers


class CfgFields(_Strict):
    """Field names of the flexi config object (cfg.batchSize_requested = 1; cfg.alloc_input = true; ... in the C++ wrapper)."""
    batch_size: str = "batchSize_requested"
    alloc_input: str = "alloc_input"
    flexibin_path: str = "flexibin_path"
    comp_name: str = "comp_name"


class SdkConfig(_Strict):
    root: str = ""                                    # SDK install directory on the board. NEVER copied into this repository.
    python_paths: list[str] = Field(default_factory=lambda: ["{root}/python"])   # added to sys.path ({root} is expanded)
    preload_libs: list[str] = Field(default_factory=list)                         # shared libraries to dlopen (RTLD_GLOBAL) before importing the binding
    python_module: str = "amba_flexi"                 # TODO: the importable module name of your SDK's Python binding
    class_name: str = "AmbaFlexi"                     # dotted paths allowed, e.g. "afi.AmbaFlexi"   (C++: vlm_amba::FlexiObj_t)
    cfg_class_name: str = "AmbaFlexiCfg"              # (C++: vlm_amba::FlexiCfg_t)
    run_mode_owner: str = "flexidag_trigger_type_t"   # object that owns the trigger-mode enum, e.g. "afi.flexidag_trigger_type_t"
    run_mode: str = "FD_TGR_MODE_BLOCK"
    run_mode_fallback_value: Optional[int] = None     # integer to pass if the enum is not exposed by the binding
    api: ApiNames = Field(default_factory=ApiNames)
    cfg_fields: CfgFields = Field(default_factory=CfgFields)
    success_code: int = 0


# ----------------------------------------------------------------------------------------------------- files
class PathsConfig(_Strict):
    base_dir: str = ""                                # relative paths below are resolved against this (default: the YAML file's folder)
    vision_flexibin: str = "/mnt/sd/vlm/vision_encoder.flexibin"
    embed_flexibin: str = "/mnt/sd/vlm/embed_tokens.flexibin"
    decoder_flexibin: str = "/mnt/sd/vlm/decoder_model_merged.flexibin"
    tokenizer_json: str = "/mnt/sd/vlm/tokenizer.json"


class EmulatorConfig(_Strict):
    """PC-only backend: runs the three ONNX graphs with ONNX Runtime behind the SAME buffer interface as the SDK, to test all host logic."""
    onnx_dir: str = "models/vlm/SmolVLM-256M-Instruct"
    vision_variant: str = ""
    embed_variant: str = "_int8"
    decoder_variant: str = "_q4"
    threads: int = 0


# ----------------------------------------------------------------------------------------------------- model geometry
class Geometry(_Strict):
    """Must match how the flexibins were compiled (SmolVLM-256M-Instruct)."""
    image_size: int = 512
    image_tokens: int = 64
    hidden: int = 576
    vocab: int = 49280
    layers: int = 30
    kv_heads: int = 3
    head_dim: int = 64
    max_past: int = 256                               # fixed KV window of the static decoder graph: prompt (~82) + generated tokens must fit
    present_is_full_cache: bool = True                # True: present.* is [1,kv,max_past+1,hd] (what the ONNX graph emits); False: only the new token
    # How valid tokens sit inside the fixed KV window. MEASURED on the ONNX graphs in models/: the graph writes the new key at index
    # sum(attention_mask)-1, i.e. it expects RIGHT-padded caches (valid entries first, mask = ones for the first past_len+1 slots).
    # The C++ reference wrapper slides a LEFT-padded window instead; use left_padded only if your flexibin graph was rewritten to that convention.
    kv_layout: Literal["right_padded", "left_padded"] = "right_padded"
    image_mean: list[float] = Field(default_factory=lambda: [0.5, 0.5, 0.5])
    image_std: list[float] = Field(default_factory=lambda: [0.5, 0.5, 0.5])


class Dtypes(_Strict):
    """int32 is what the ADK conversion script produces (the ADK input format has no int64); int64 only if your flexibins were built that way."""
    token_id: Literal["int64", "int32", "uint16"] = "int32"
    mask: Literal["int64", "int32", "int8"] = "int32"
    position: Literal["int64", "int32", "int8"] = "int32"   # int8 is only valid while position <= 127


class TensorIndices(_Strict):
    """Tensor order inside each flexibin (verify against the flexibin shapes json)."""
    vis_in_pixels: int = 0
    vis_in_pixel_mask: int = 1
    vis_out_features: int = 0
    emb_in_ids: int = 0
    emb_out_embeds: int = 0
    dec_in_embeds: int = 0
    dec_in_mask: int = 1
    dec_in_pos: int = 2
    dec_in_past_base: int = 3                         # past_key_values.<L>.key = base + 2L, .value = base + 2L + 1
    dec_out_logits: int = 0
    dec_out_present_base: int = 1                     # present.<L>.key = base + 2L, .value = base + 2L + 1


class GenerationConfig(_Strict):
    max_new_tokens: int = 64


class PromptConfig(_Strict):
    prefix: str = "<|im_start|>User:"
    fake_token: str = "<fake_token_around_image>"
    global_token: str = "<global-img>"
    image_token: str = "<image>"
    suffix: str = "<end_of_utterance>\nAssistant:"
    stop_token: str = "<end_of_utterance>"


# ----------------------------------------------------------------------------------------------------- severity policy
class SeverityRule(_Strict):
    latency_budget_ms: float
    action: Literal["detector_only", "vlm", "defer"] = "vlm"
    max_new_tokens: int = 24
    question: str = "Describe this object in one short sentence."
    act_now: bool = False                             # act on the detector result at once; the VLM only confirms afterwards


class LatencyPrior(_Strict):
    """PLACEHOLDERS: replace with numbers measured on the board (python -m amba_vlm run prints them). The planner then learns from every run."""
    vision_ms: float = 100.0
    decoder_step_ms: float = 15.0
    embed_ms: float = 2.0
    ema: float = 0.3


class SeverityConfig(_Strict):
    class_severity: dict[str, str] = Field(default_factory=lambda: {"person": "CRITICAL", "car": "HIGH", "truck": "HIGH", "boat": "MEDIUM"})
    default_severity: str = "LOW"
    min_score: float = 0.4
    min_vlm_tokens: int = 3
    levels: dict[str, SeverityRule] = Field(default_factory=lambda: {
        "CRITICAL": SeverityRule(latency_budget_ms=300, action="detector_only", act_now=True),
        "HIGH": SeverityRule(latency_budget_ms=1500, action="vlm", max_new_tokens=8, question="What is it doing? One short phrase.", act_now=True),
        "MEDIUM": SeverityRule(latency_budget_ms=4000, action="vlm", max_new_tokens=24),
        "LOW": SeverityRule(latency_budget_ms=20000, action="vlm", max_new_tokens=64, question="Describe this object."),
    })
    latency: LatencyPrior = Field(default_factory=LatencyPrior)


class AmbaConfig(_Strict):
    backend: Literal["auto", "sdk", "onnx_emulator"] = "auto"
    sdk: SdkConfig = Field(default_factory=SdkConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    emulator: EmulatorConfig = Field(default_factory=EmulatorConfig)
    geometry: Geometry = Field(default_factory=Geometry)
    dtypes: Dtypes = Field(default_factory=Dtypes)
    tensors: TensorIndices = Field(default_factory=TensorIndices)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    prompt: PromptConfig = Field(default_factory=PromptConfig)
    severity: SeverityConfig = Field(default_factory=SeverityConfig)

    config_dir: str = Field(default="", exclude=True)  # set by load_config

    # ---- resolved values -------------------------------------------------------------------------------------
    def sdk_root(self) -> str:
        return os.environ.get("AMBA_SDK_ROOT") or self.sdk.root

    def expand(self, value: str) -> str:
        return value.replace("{root}", self.sdk_root()).replace("{sdk_root}", self.sdk_root())

    def resolve(self, value: str) -> str:
        """Expand {root} and resolve a relative path against base_dir (or the YAML file's folder)."""
        v = self.expand(value)
        p = Path(v)
        if p.is_absolute() or v.startswith("/"):
            return v
        base = Path(self.expand(self.paths.base_dir)) if self.paths.base_dir else Path(self.config_dir or ".")
        return str((base / p).resolve())

    def resolve_env(self, env: Optional[dict] = None) -> dict[str, str]:
        """Final flexibin / tokenizer paths after the environment overrides (env wins, like the C++ wrapper)."""
        e = os.environ if env is None else env
        pick = lambda var, val: e.get(var) or self.resolve(val)
        return {"vision": pick("VLM_FLEXIBIN_VISION", self.paths.vision_flexibin), "embed": pick("VLM_FLEXIBIN_EMBED", self.paths.embed_flexibin),
                "decoder": pick("VLM_FLEXIBIN_DECODER", self.paths.decoder_flexibin), "tokenizer": pick("VLM_TOKENIZER_JSON", self.paths.tokenizer_json)}


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "amba_vlm.yaml"


def load_config(path: Optional[str | Path] = None, overrides: Optional[dict] = None) -> AmbaConfig:
    """Load the YAML file (path, else env AMBA_VLM_CONFIG, else config/amba_vlm.yaml) and apply optional dict overrides."""
    p = Path(path or os.environ.get("AMBA_VLM_CONFIG") or DEFAULT_CONFIG)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {} if p.exists() else {}
    if overrides:
        data = _merge(data, overrides)
    cfg = AmbaConfig(**data)
    cfg.config_dir = str(p.resolve().parent)
    return cfg


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
