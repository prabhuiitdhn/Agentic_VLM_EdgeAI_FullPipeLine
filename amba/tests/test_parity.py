"""Parity with the reference implementations on the REAL SmolVLM files. Skipped when the model folder / transformers are not present."""
from pathlib import Path

import numpy as np
import pytest

from amba_vlm.config import load_config

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "vlm" / "SmolVLM-256M-Instruct"
CFG = Path(__file__).resolve().parents[1] / "config" / "amba_vlm.pc.yaml"
pytestmark = pytest.mark.skipif(not (MODEL / "onnx" / "decoder_model_merged_q4.onnx").exists(), reason="SmolVLM ONNX files not present")


def crop():
    rng = np.random.default_rng(0)
    img = np.zeros((150, 240, 3), np.uint8)
    img[:] = (30, 60, 200)                                # a red-ish block on noise: a trivially describable crop (RGB)
    img[40:110, 60:180] = (200, 40, 40)
    return np.clip(img + rng.integers(0, 12, img.shape), 0, 255).astype(np.uint8)


def test_prompt_ids_and_pixels_match_the_huggingface_processor():
    transformers = pytest.importorskip("transformers")
    from PIL import Image

    from amba_vlm.host import HostTokenizer, preprocess, prompt_ids

    cfg = load_config(CFG)
    proc = transformers.AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    proc.image_processor.do_image_splitting = False
    q = "What color is the boat?"
    text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True)
    ref = proc(text=text, images=[Image.fromarray(crop())], return_tensors="np")
    assert prompt_ids(HostTokenizer(str(MODEL / "tokenizer.json")), cfg, q) == ref["input_ids"][0].tolist()
    mine = preprocess(crop(), 512, [0.5] * 3, [0.5] * 3)
    assert ref["pixel_attention_mask"].all()                                   # the board's "all-ones mask" assumption holds
    assert float(np.abs(mine - ref["pixel_values"][0, 0]).max()) < 0.05        # same resize + normalisation (tolerance: resampling details)


def test_emulated_board_pipeline_gives_the_same_answer_as_the_reference_vlm():
    pytest.importorskip("onnxruntime")
    from amba_vlm.pipeline import VLMAmbaFwk

    cfg = load_config(CFG)
    assert cfg.geometry.kv_layout == "right_padded"
    fwk = VLMAmbaFwk(cfg)
    assert fwk.backend_name == "onnx_emulator" and fwk.vlm_amba_init() == 0
    q = "What color is the object? Answer with one word."
    assert fwk.vlm_amba_main(crop(), q, 6) == 0
    mine = fwk.get_text().strip().lower()

    from edgevlm.core.config import load_config as edge_cfg
    from edgevlm.runtime.profiler import Profiler
    from edgevlm.vlm.smolvlm_onnx import SmolVlmOnnx

    ec = edge_cfg(None, {"vlm": {"model_dir": str(MODEL), "variant": "", "vision_variant": "", "embed_variant": "_int8", "decoder_variant": "_q4"}})
    ref = SmolVlmOnnx(ec, Profiler()).describe(crop()[:, :, ::-1].copy(), q, 6).strip().lower()
    print("amba port :", repr(mine), "| reference:", repr(ref), "| timings:", {k: round(v) for k, v in fwk.stats.items()})
    assert mine and mine == ref
