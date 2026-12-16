"""SmolVLM-style VLM running entirely on ONNX Runtime (three sessions + a KV-cache decode loop).

Expected folder (you provide it; nothing is downloaded by this project):
    <model_dir>/config.json, generation_config.json, preprocessor_config.json,
                tokenizer.json, tokenizer_config.json, special_tokens_map.json, ...
    <model_dir>/onnx/vision_encoder{variant}.onnx
    <model_dir>/onnx/embed_tokens{variant}.onnx
    <model_dir>/onnx/decoder_model_merged{variant}.onnx

Data flow for ONE answer (see docs/interview/05_vlm_onnx_generation_loop.md):
  1. processor: chat template + image -> input_ids, attention_mask, pixel_values, pixel_attention_mask
  2. embed_tokens: input_ids -> token embeddings
  3. vision_encoder: pixels -> image features; they REPLACE the embeddings at <image> token slots
  4. decoder (prefill): embeddings + empty KV cache -> logits + KV cache for the whole prompt
  5. decoder (decode, loop): feed ONE new token + cached K/V -> next logits; greedy argmax until EOS
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from edgevlm.core.config import AppConfig
from edgevlm.core.errors import ModelFileError, VlmError
from edgevlm.core.interfaces import VLM
from edgevlm.core.registry import VLMS
from edgevlm.core.types import Image
from edgevlm.runtime.ort_session import OrtSession
from edgevlm.runtime.profiler import Profiler

ONNX_FILES = {
    "vision": "vision_encoder",
    "embed": "embed_tokens",
    "decoder": "decoder_model_merged",
}


@dataclass
class ModelInfo:
    image_token_id: int
    stop_ids: set[int]
    past_names: list[str]
    present_to_past: dict[str, str]
    num_kv_heads: int
    head_dim: int
    past_dtype: Any


def _as_id_set(value: Any) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {int(v) for v in value}
    return {int(value)}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def build_model_info(decoder: Any, model_dir: Path, processor: Any) -> ModelInfo:
    """Collect everything the decode loop needs. Prefer ONNX metadata over config.json."""
    config = _read_json(model_dir / "config.json")
    gen_config = _read_json(model_dir / "generation_config.json")
    text_cfg = config.get("text_config", {})

    past_names = [n for n in decoder.input_names if n.startswith("past_key_values")]
    if not past_names:
        raise VlmError("Decoder has no 'past_key_values.*' inputs; this is not a merged KV-cache decoder.")
    shape = decoder.input_shape(past_names[0])  # [batch, kv_heads, past_len, head_dim]
    kv_heads = shape[1] if isinstance(shape[1], int) else text_cfg.get("num_key_value_heads")
    head_dim = shape[3] if len(shape) > 3 and isinstance(shape[3], int) else text_cfg.get("head_dim")
    if head_dim is None and text_cfg.get("hidden_size") and text_cfg.get("num_attention_heads"):
        head_dim = text_cfg["hidden_size"] // text_cfg["num_attention_heads"]
    if not kv_heads or not head_dim:
        raise VlmError("Cannot determine KV-cache shape from the decoder or config.json.")

    out_names = decoder.output_names[1:]  # output 0 = logits
    present_to_past: dict[str, str] = {}
    for i, name in enumerate(out_names):
        candidate = name.replace("present", "past_key_values", 1)
        present_to_past[name] = candidate if candidate in past_names else past_names[i]

    image_token_id = config.get("image_token_id", getattr(processor, "image_token_id", None))
    if image_token_id is None:
        raise VlmError("image_token_id not found in config.json or on the processor.")

    stop_ids = _as_id_set(text_cfg.get("eos_token_id")) | _as_id_set(config.get("eos_token_id"))
    stop_ids |= _as_id_set(gen_config.get("eos_token_id"))
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        end_id = tokenizer.convert_tokens_to_ids("<end_of_utterance>")
        if isinstance(end_id, int) and end_id >= 0 and end_id != getattr(tokenizer, "unk_token_id", None):
            stop_ids.add(end_id)
        if getattr(tokenizer, "eos_token_id", None) is not None:
            stop_ids.add(int(tokenizer.eos_token_id))

    return ModelInfo(
        int(image_token_id), stop_ids, past_names, present_to_past,
        int(kv_heads), int(head_dim), decoder.input_dtype(past_names[0]),
    )


class SmolVlmOnnx(VLM):
    name = "smolvlm_onnx"

    def __init__(
        self,
        config: AppConfig,
        profiler: Optional[Profiler] = None,
        *,
        sessions: Optional[dict[str, Any]] = None,  # injection point for tests
        processor: Any = None,
    ) -> None:
        self._cfg = config.vlm
        self._profiler = profiler or Profiler()
        model_dir = config.resolve(self._cfg.model_dir)

        if sessions is None:
            onnx_dir = model_dir / "onnx"
            variants = {
                "vision": self._cfg.vision_variant,
                "embed": self._cfg.embed_variant,
                "decoder": self._cfg.decoder_variant,
            }
            sessions = {
                key: OrtSession(
                    onnx_dir / f"{stem}{self._cfg.variant if variants[key] is None else variants[key]}.onnx",
                    config.runtime, name=f"vlm_{key}", profiler=self._profiler,
                )
                for key, stem in ONNX_FILES.items()
            }
        self._vision, self._embed, self._decoder = sessions["vision"], sessions["embed"], sessions["decoder"]
        self._feature_cache: Optional[tuple[str, np.ndarray]] = None  # (hash of pixel_values, features)

        self._processor = processor if processor is not None else self._load_processor(model_dir)
        self._info = build_model_info(self._decoder, model_dir, self._processor)
        self._decoder_inputs = set(self._decoder.input_names)

    def _load_processor(self, model_dir: Path) -> Any:
        if not model_dir.exists():
            raise ModelFileError(f"VLM model directory not found: {model_dir} (set vlm.model_dir in your config).")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never touch the network
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torchvision beta-transforms chatter on import
            from transformers import AutoProcessor  # imported lazily: heavy

            processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        image_processor = getattr(processor, "image_processor", None)
        if image_processor is not None and hasattr(image_processor, "do_image_splitting"):
            image_processor.do_image_splitting = bool(self._cfg.image_splitting)
        return processor

    # ---- public API -------------------------------------------------------------------
    def describe(self, image: Image, prompt: str, max_new_tokens: int = 96) -> str:
        with self._profiler.stage("vlm.preprocess"):
            inputs = self._encode(prompt, image)
        return self._generate(inputs, max_new_tokens)

    def generate_text(self, prompt: str, max_new_tokens: int = 96) -> str:
        with self._profiler.stage("vlm.preprocess"):
            inputs = self._encode(prompt, None)
        return self._generate(inputs, max_new_tokens)

    def warmup(self) -> None:
        self.describe(np.full((64, 64, 3), 127, dtype=np.uint8), "Describe the image.", max_new_tokens=1)

    # ---- internals --------------------------------------------------------------------
    def _encode(self, prompt: str, image: Optional[Image]) -> dict[str, np.ndarray]:
        content: list[dict[str, str]] = []
        if image is not None:
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        text = self._processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True
        )
        if image is None:
            return dict(self._processor(text=text, return_tensors="np"))
        from PIL import Image as PilImage

        pil = PilImage.fromarray(np.ascontiguousarray(image[:, :, ::-1]))  # BGR -> RGB
        return dict(self._processor(text=text, images=[pil], return_tensors="np"))

    def _generate(self, inputs: dict[str, np.ndarray], max_new_tokens: int) -> str:
        info = self._info
        prompt_ids = inputs["input_ids"].astype(np.int64)
        input_ids = prompt_ids
        attention_mask = inputs["attention_mask"].astype(np.int64)
        position_ids = np.cumsum(attention_mask, axis=-1)
        batch = prompt_ids.shape[0]
        past = {
            n: np.zeros([batch, info.num_kv_heads, 0, info.head_dim], dtype=info.past_dtype)
            for n in info.past_names
        }
        generated: list[int] = []

        for step in range(max_new_tokens):
            with self._profiler.stage("vlm.embed"):
                embeds = self._embed.run({"input_ids": input_ids})[0]
            if step == 0 and "pixel_values" in inputs:
                embeds = self._merge_image_features(embeds, prompt_ids, inputs)

            feeds = {
                "inputs_embeds": embeds,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                **past,
            }
            feeds = {k: v for k, v in feeds.items() if k in self._decoder_inputs}
            with self._profiler.stage("vlm.prefill" if step == 0 else "vlm.decode"):
                outputs = self._decoder.run(feeds)

            next_id = int(np.argmax(outputs[0][0, -1]))
            if next_id in info.stop_ids:
                break
            generated.append(next_id)
            for name, value in zip(self._decoder.output_names[1:], outputs[1:]):
                past[info.present_to_past[name]] = value
            input_ids = np.array([[next_id]], dtype=np.int64)
            attention_mask = np.concatenate([attention_mask, np.ones((batch, 1), dtype=np.int64)], axis=1)
            position_ids = position_ids[:, -1:] + 1

        self._profiler.incr("vlm.generated_tokens", len(generated))
        if not generated:
            return ""
        return self._processor.batch_decode([generated], skip_special_tokens=True)[0].strip()

    def _vision_features(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        """Run the (expensive) vision encoder, or reuse the last result for the same pixels.

        An agent asks several questions about ONE crop; only the text changes, the pixels do not.
        """
        key = hashlib.blake2b(np.ascontiguousarray(feeds["pixel_values"]).tobytes(), digest_size=16).hexdigest()
        if self._cfg.cache_image_features and self._feature_cache and self._feature_cache[0] == key:
            self._profiler.incr("vlm.vision_cache_hits")
            return self._feature_cache[1]
        with self._profiler.stage("vlm.vision"):
            features = self._vision.run(feeds)[0]
        self._feature_cache = (key, features)
        return features

    def _merge_image_features(
        self, embeds: np.ndarray, prompt_ids: np.ndarray, inputs: dict[str, np.ndarray]
    ) -> np.ndarray:
        feeds = {"pixel_values": inputs["pixel_values"]}
        if "pixel_attention_mask" in inputs:
            feeds["pixel_attention_mask"] = inputs["pixel_attention_mask"].astype(np.bool_)
        features = self._vision_features(feeds)
        slots = prompt_ids == self._info.image_token_id
        flat = features.reshape(-1, features.shape[-1])
        if int(slots.sum()) != flat.shape[0]:
            raise VlmError(
                f"Image-token mismatch: prompt has {int(slots.sum())} <image> slots but the vision encoder "
                f"produced {flat.shape[0]} feature vectors. Check preprocessor_config.json / image_splitting."
            )
        merged = embeds.copy()
        merged[slots] = flat.astype(merged.dtype, copy=False)
        return merged


@VLMS.register("smolvlm_onnx")
def _build(config: AppConfig, profiler: Optional[Profiler] = None, **_) -> VLM:
    return SmolVlmOnnx(config, profiler)
