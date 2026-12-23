"""Host-side CPU work that the C++ wrapper takes from src/core: image preprocessing, prompt text and tokenizer. No SDK involved."""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from amba_vlm.config import AmbaConfig, PromptConfig


# ------------------------------------------------------------------------------------------------ image
def preprocess(image_rgb: np.ndarray, size: int, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """RGB uint8 HxWx3 -> Lanczos resize to size x size -> (x/255 - mean) / std -> CHW float32 (contiguous).
    Squashes non-square crops to a square, exactly as the C++ code does; the Hugging Face processor also yields a full 512x512 image with an
    all-ones pixel_attention_mask for SmolVLM with image splitting off (parity is checked in tests/test_parity.py when transformers is installed)."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"expected an RGB image HxWx3, got {image_rgb.shape}")
    img = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    try:
        from PIL import Image

        resized = np.asarray(Image.fromarray(img).resize((size, size), Image.LANCZOS))
    except ImportError:  # board without Pillow: OpenCV Lanczos
        import cv2

        resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
    x = resized.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image_bgr[:, :, ::-1])


# ------------------------------------------------------------------------------------------------ tokenizer
class TokenizerLike(Protocol):
    def token_to_id(self, token: str) -> int | None: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


class HostTokenizer:
    """tokenizer.json through the Hugging Face `tokenizers` package (pure CPU; pip install tokenizers)."""

    def __init__(self, path: str) -> None:
        from tokenizers import Tokenizer

        self._t = Tokenizer.from_file(path)

    def token_to_id(self, token: str) -> int | None:
        return self._t.token_to_id(token)

    def encode(self, text: str) -> list[int]:
        return list(self._t.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int]) -> str:
        return self._t.decode(list(ids), skip_special_tokens=True)


# ------------------------------------------------------------------------------------------------ prompt
def build_prompt(p: PromptConfig, image_tokens: int, question: str) -> str:
    """What Idefics3Processor.apply_chat_template + image-token expansion produces for ONE image (no splitting)."""
    return f"{p.prefix}{p.fake_token}{p.global_token}{p.image_token * image_tokens}{p.fake_token}{question}{p.suffix}"


def prompt_ids(tok: TokenizerLike, cfg: AmbaConfig, question: str) -> list[int]:
    return tok.encode(build_prompt(cfg.prompt, cfg.geometry.image_tokens, question))
