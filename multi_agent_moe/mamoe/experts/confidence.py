"""Turn the VLM's own next-token probabilities into a confidence score, WITHOUT modifying the edgevlm code.

Greedy decoding picks argmax, so the probability of the chosen token is simply max(softmax(logits)). We wrap the decoder
ONNX session in a proxy that records that value at every step. Sequence confidence = geometric mean over the
GENERATED tokens (the stop-token step is excluded).

Caveat to remember in interviews: token probability is a weak, often over-confident proxy for correctness. It is
measured, not assumed: see docs/04_experiments.md (does confidence separate right from wrong answers?).
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np


class ProbedSession:
    """Transparent proxy around an OrtSession-like object; records max-softmax of the last position per run()
    and keeps the FULL logits of the first run (= the first generated token), used to score answer options."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.token_probs: list[float] = []
        self.first_logits: Optional[np.ndarray] = None

    def __getattr__(self, name: str) -> Any:  # input_names, output_names, input_shape, input_dtype, ...
        return getattr(self._inner, name)

    def run(self, feeds, output_names=None):
        outputs = self._inner.run(feeds, output_names)
        logits = np.asarray(outputs[0])[0, -1].astype(np.float64)
        if not self.token_probs:
            self.first_logits = logits.astype(np.float32)
        self.token_probs.append(float(1.0 / np.exp(logits - logits.max()).sum()))
        return outputs

    def reset(self) -> None:
        self.token_probs = []
        self.first_logits = None


def option_probabilities(logits: np.ndarray, tokenizer: Any, options: list[str]) -> Optional[dict[str, float]]:
    """P(first generated token starts option) for each option, normalised over the options.

    This is the model's OWN belief about which answer it would give: no sampling, no extra generation. Returns None when two
    options share a first token (ambiguous) so the caller can fall back to a text answer."""
    probs = np.exp(logits.astype(np.float64) - logits.max())
    probs /= probs.sum()
    ids_per_option: dict[str, set[int]] = {}
    for opt in options:
        ids: set[int] = set()
        for variant in (opt, opt.capitalize(), " " + opt, " " + opt.capitalize()):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if len(enc):
                ids.add(int(enc[0]))
        ids_per_option[opt] = ids
    seen: set[int] = set()
    for ids in ids_per_option.values():
        if seen & ids:
            return None
        seen |= ids
    raw = {opt: float(sum(probs[i] for i in ids)) for opt, ids in ids_per_option.items()}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()} if total > 0 else None


def sequence_confidence(token_probs: list[float], n_generated: int) -> float:
    probs = np.clip(np.asarray(token_probs[:max(n_generated, 0)], dtype=np.float64), 1e-9, 1.0)
    if probs.size == 0:
        return 0.0
    return float(np.exp(np.log(probs).mean()))
