"""Tensor specification of the three flexibins: index -> (ONNX name, dtype, shape). One source of truth used by the pipeline
(to wrap SDK buffers with the right dtype / shape) and by the ONNX emulator (to allocate buffers and map indices to graph names)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amba_vlm.config import AmbaConfig

ROLES = ("vision", "embed", "decoder")
COMP_NAMES = {"vision": "vlm_vision_encoder", "embed": "vlm_embed_tokens", "decoder": "vlm_decoder_merged"}  # comp_name in the C++ InitOne() calls
ONNX_STEMS = {"vision": "vision_encoder", "embed": "embed_tokens", "decoder": "decoder_model_merged"}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: np.dtype
    shape: tuple[int, ...]

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * self.dtype.itemsize


@dataclass(frozen=True)
class ModelSpec:
    inputs: dict[int, TensorSpec]
    outputs: dict[int, TensorSpec]


def build_specs(cfg: AmbaConfig) -> dict[str, ModelSpec]:
    g, t, d = cfg.geometry, cfg.tensors, cfg.dtypes
    f32, tok, mask, pos = np.dtype("float32"), np.dtype(d.token_id), np.dtype(d.mask), np.dtype(d.position)
    past_shape = (1, g.kv_heads, g.max_past, g.head_dim)
    present_len = g.max_past + 1 if g.present_is_full_cache else 1
    present_shape = (1, g.kv_heads, present_len, g.head_dim)

    dec_in = {t.dec_in_embeds: TensorSpec("inputs_embeds", f32, (1, 1, g.hidden)),
              t.dec_in_mask: TensorSpec("attention_mask", mask, (1, g.max_past + 1)),
              t.dec_in_pos: TensorSpec("position_ids", pos, (1, 1))}
    dec_out = {t.dec_out_logits: TensorSpec("logits", f32, (1, 1, g.vocab))}
    for layer in range(g.layers):
        for j, kind in enumerate(("key", "value")):
            dec_in[t.dec_in_past_base + 2 * layer + j] = TensorSpec(f"past_key_values.{layer}.{kind}", f32, past_shape)
            dec_out[t.dec_out_present_base + 2 * layer + j] = TensorSpec(f"present.{layer}.{kind}", f32, present_shape)
    return {
        "vision": ModelSpec({t.vis_in_pixels: TensorSpec("pixel_values", f32, (1, 1, 3, g.image_size, g.image_size)),
                             t.vis_in_pixel_mask: TensorSpec("pixel_attention_mask", np.dtype("uint8"), (1, 1, g.image_size, g.image_size))},
                            {t.vis_out_features: TensorSpec("image_features", f32, (1, g.image_tokens, g.hidden))}),
        "embed": ModelSpec({t.emb_in_ids: TensorSpec("input_ids", tok, (1, 1))}, {t.emb_out_embeds: TensorSpec("inputs_embeds", f32, (1, 1, g.hidden))}),
        "decoder": ModelSpec(dec_in, dec_out),
    }
