"""Tests the KV-cache generation loop of SmolVlmOnnx with fake ONNX sessions (no model files needed)."""
import json

import numpy as np
import pytest

from edgevlm.core.config import load_config
from edgevlm.core.errors import VlmError
from edgevlm.vlm.smolvlm_onnx import SmolVlmOnnx

D, HEADS, HEAD_DIM, VOCAB = 4, 2, 3, 20
IMAGE_TOKEN, STOP = 9, 7


class FakeSession:
    def __init__(self, input_names, output_names, fn, shapes=None):
        self.input_names, self.output_names = input_names, output_names
        self._fn, self._shapes, self.calls = fn, shapes or {}, []

    def input_shape(self, name):
        return self._shapes.get(name, ["batch", 1])

    def input_dtype(self, name):
        return np.float32

    def run(self, feeds, output_names=None):
        self.calls.append({k: np.array(v, copy=True) for k, v in feeds.items()})
        return self._fn(feeds)


class FakeTokenizer:
    unk_token_id = 0
    eos_token_id = None

    def convert_tokens_to_ids(self, token):
        return STOP


class FakeProcessor:
    image_token_id = IMAGE_TOKEN
    tokenizer = FakeTokenizer()

    def __init__(self, image_slots=2):
        self.image_slots = image_slots

    def apply_chat_template(self, messages, add_generation_prompt):
        return "PROMPT"

    def __call__(self, text, images=None, return_tensors="np"):
        ids = [1] + ([IMAGE_TOKEN] * self.image_slots if images else []) + [2]
        out = {"input_ids": np.array([ids]), "attention_mask": np.ones((1, len(ids)), dtype=np.int64)}
        if images:
            fill = float(np.asarray(images[0]).mean())  # different pixels -> different pixel_values
            out["pixel_values"] = np.full((1, 1, 3, 4, 4), fill, dtype=np.float32)
            out["pixel_attention_mask"] = np.ones((1, 1, 4, 4), dtype=np.int64)
        return out

    def batch_decode(self, sequences, skip_special_tokens=True):
        return [" ".join(f"t{i}" for i in seq) for seq in sequences]


def build(tmp_path, processor=None, script=(5, 6, STOP)):
    (tmp_path / "config.json").write_text(json.dumps({"image_token_id": IMAGE_TOKEN}))
    embed = FakeSession(["input_ids"], ["inputs_embeds"],
                        lambda f: [np.repeat(f["input_ids"][..., None], D, axis=2).astype(np.float32)])
    vision = FakeSession(["pixel_values", "pixel_attention_mask"], ["image_features"],
                         lambda f: [np.full((1, 2, D), 9.0, dtype=np.float32)])
    counter = {"n": 0}

    def decoder_fn(feeds):
        t = feeds["inputs_embeds"].shape[1]
        logits = np.zeros((1, t, VOCAB), dtype=np.float32)
        logits[0, -1, script[min(counter["n"], len(script) - 1)]] = 1.0
        counter["n"] += 1
        past_len = feeds["past_key_values.0.key"].shape[2]
        kv = np.ones((1, HEADS, past_len + t, HEAD_DIM), dtype=np.float32)
        return [logits, kv, kv]

    shapes = {"past_key_values.0.key": ["batch", HEADS, "past", HEAD_DIM],
              "past_key_values.0.value": ["batch", HEADS, "past", HEAD_DIM]}
    decoder = FakeSession(
        ["inputs_embeds", "attention_mask", "position_ids", "past_key_values.0.key", "past_key_values.0.value"],
        ["logits", "present.0.key", "present.0.value"], decoder_fn, shapes)
    cfg = load_config(None, {"vlm": {"model_dir": str(tmp_path)}})
    vlm = SmolVlmOnnx(cfg, sessions={"vision": vision, "embed": embed, "decoder": decoder},
                      processor=processor or FakeProcessor())
    return vlm, embed, vision, decoder


IMG = np.zeros((32, 32, 3), dtype=np.uint8)


def test_generation_loop_stops_at_eos_and_excludes_it(tmp_path):
    vlm, *_ = build(tmp_path)
    assert vlm.describe(IMG, "hi", max_new_tokens=10) == "t5 t6"


def test_image_features_replace_image_token_embeddings_in_prefill(tmp_path):
    vlm, _, vision, decoder = build(tmp_path)
    vlm.describe(IMG, "hi")
    prefill = decoder.calls[0]["inputs_embeds"][0]  # tokens: [1, IMG, IMG, 2]
    assert (prefill[1:3] == 9.0).all() and (prefill[0] == 1.0).all() and (prefill[3] == 2.0).all()
    assert len(vision.calls) == 1  # vision encoder runs once, not per token


def test_kv_cache_grows_and_masks_extend(tmp_path):
    vlm, _, _, decoder = build(tmp_path)
    vlm.describe(IMG, "hi")
    prefill, step1 = decoder.calls[0], decoder.calls[1]
    assert prefill["past_key_values.0.key"].shape[2] == 0
    assert step1["inputs_embeds"].shape[1] == 1  # decode feeds ONE token
    assert step1["past_key_values.0.key"].shape[2] == 4  # whole prompt cached
    assert step1["attention_mask"].shape[1] == 5 and step1["position_ids"][0, 0] == 5


def test_max_new_tokens_caps_generation(tmp_path):
    vlm, *_ = build(tmp_path, script=(5,))
    assert vlm.describe(IMG, "hi", max_new_tokens=3) == "t5 t5 t5"


def test_text_only_skips_vision_encoder(tmp_path):
    vlm, _, vision, _ = build(tmp_path)
    assert vlm.generate_text("hello") == "t5 t6" and vision.calls == []


def test_vision_features_are_reused_for_several_questions_about_the_same_crop(tmp_path):
    vlm, _, vision, _ = build(tmp_path)
    vlm.describe(IMG, "what color?")
    vlm.describe(IMG, "what shape?")
    assert len(vision.calls) == 1  # same pixels -> encoder skipped the 2nd time
    vlm.describe(np.full((32, 32, 3), 255, dtype=np.uint8), "what color?")
    assert len(vision.calls) == 2  # different pixels -> must recompute


def test_feature_cache_can_be_disabled(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"image_token_id": IMAGE_TOKEN}))
    vlm, _, vision, _ = build(tmp_path)
    vlm._cfg.cache_image_features = False
    vlm.describe(IMG, "a")
    vlm.describe(IMG, "b")
    assert len(vision.calls) == 2


def test_image_slot_mismatch_is_detected(tmp_path):
    vlm, *_ = build(tmp_path, processor=FakeProcessor(image_slots=3))
    with pytest.raises(VlmError, match="Image-token mismatch"):
        vlm.describe(IMG, "hi")
