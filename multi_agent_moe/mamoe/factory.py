"""Builds experts from the config. This is where real models are loaded (slow: a few seconds each)."""
from __future__ import annotations

from mamoe import adapters
from mamoe.config import SystemConfig
from mamoe.experts.base import Expert
from mamoe.experts.classical import GeometryExpert, PixelExpert
from mamoe.experts.confidence import ProbedSession
from mamoe.experts.vlm_expert import VlmExpert


def build_experts(cfg: SystemConfig) -> list[Expert]:
    experts: list[Expert] = []
    model_dir = None
    loaded: dict[tuple[str, str, str], tuple] = {}  # identical weights are loaded ONCE and shared (RAM is the scarce resource on a phone)
    for ec in cfg.experts:
        if ec.kind == "vlm":
            model_dir = model_dir or adapters.find_vlm_dir(cfg.vlm_model_dir)
            key = (ec.vision_variant, ec.embed_variant, ec.decoder_variant)
            if key not in loaded:
                vlm, profiler = adapters.load_vlm(model_dir, *key, cfg.intra_op_threads)
                probe = ProbedSession(vlm._decoder)  # record token probabilities for confidence (no edgevlm change needed)
                vlm._decoder = probe
                loaded[key] = (vlm, profiler, probe)
            vlm, profiler, probe = loaded[key]  # experts run one at a time on the FIFO bus, so sharing the probe is safe
            experts.append(VlmExpert(ec.name, vlm, probe, lambda p=profiler: int(p.counter("vlm.generated_tokens")),
                                     ec.style, ec.padding, tokenizer=getattr(getattr(vlm, "_processor", None), "tokenizer", None)))
        elif ec.kind == "pixel":
            experts.append(PixelExpert(ec.name, cfg.pixel_quality_aware))
        else:
            experts.append(GeometryExpert(ec.name))
    return experts
