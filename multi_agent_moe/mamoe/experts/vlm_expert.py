"""Neural expert: a SmolVLM wrapped as an agent. Several instances can coexist with DIFFERENT views/prompts/precision.

Why two VLM experts are not redundant (and where they still are): they differ in prompt wording ("style") and in the
crop they see ("padding"), which decorrelates their mistakes a little. They share one 256M model family, so their errors stay
partly correlated; the pixel expert is the truly independent voice. docs/04_experiments.md measures this.

Every answer carries a CONFIDENCE taken from the model's own token probabilities (see confidence.py).
"""
from __future__ import annotations

import hashlib
import re
import time
from typing import Any, Callable, Optional

from mamoe.beliefs import normalize_belief, uniform_belief
from mamoe.blackboard import Region
from mamoe.claims import ABSTAIN, Claim
from mamoe.colors import normalize_color
from mamoe.experts.base import Expert
from mamoe.experts.confidence import ProbedSession, option_probabilities, sequence_confidence

# aspect -> (question template, max answer tokens)
TEMPLATES: dict[str, dict[str, tuple[str, int]]] = {
    "standard": {
        "color": ("What is the main color of this {label}? Answer in one or two words.", 6),
        "text": ("What text is written on this {label}? If there is none, answer none.", 10),
        "condition": ("What is the condition of this {label} (for example new, worn or damaged)? Answer in one or two words.", 6),
        "material": ("What material does this {label} look like it is made of? Answer in one or two words.", 6),
        "shape": ("What is the shape of this {label}? Answer in one or two words.", 6),
        "features": ("What is one distinctive feature of this {label}? Answer briefly.", 16),
        "caption": ("Describe this image in one sentence.", 40),
    },
    "alt": {
        "color": ("Look at the {label}. What color is it? Answer with a single color word.", 5),
        "text": ("Read any text or logo on this {label}. If you see none, answer none.", 10),
        "condition": ("Is this {label} damaged, worn or in good condition? Answer in a few words.", 6),
        "material": ("What is this {label} made of? Answer in one or two words.", 6),
        "shape": ("Describe the shape of this {label} in one or two words.", 6),
        "features": ("What stands out about this {label}? Answer briefly.", 16),
        "caption": ("What is shown in this picture? Answer in one sentence.", 40),
    },
}
PRIOR_COMPETENCE = {"color": 0.70, "text": 0.60, "caption": 0.70, "condition": 0.30, "material": 0.40, "shape": 0.50, "features": 0.40}
PRIOR_COST_MS = {"caption": 900.0, "text": 700.0}  # first question on a crop also pays the ~1.1 s vision encoder
_NONE = {"none", "nothing", "no text", "n/a", "not visible"}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).strip("\"'`").rstrip(".!").strip()


def _valid_caption(text: str) -> bool:
    return len(re.findall(r"[A-Za-z]+", text or "")) >= 3


class VlmExpert(Expert):
    kind = "vlm"

    def __init__(self, name: str, vlm: Any, probe: Optional[ProbedSession] = None,
                 token_counter: Optional[Callable[[], int]] = None, style: str = "standard",
                 padding: float = 0.0, memoize: bool = True, tokenizer: Any = None) -> None:
        super().__init__(name)
        self.vlm, self.probe, self.style, self.padding, self.memoize = vlm, probe, style, padding, memoize
        self.tokenizer = tokenizer
        self._token_counter = token_counter
        self._memo: dict[tuple[str, str], tuple[str, float, float]] = {}
        self._assess_memo: dict[tuple[str, str], tuple[dict[str, float], float]] = {}
        self.tokens = 0  # generated tokens (a direct measure of decode work)

    def stats(self) -> dict[str, float]:
        return {**super().stats(), "tokens": self.tokens}

    # ---- bidding -----------------------------------------------------------------------------------------
    def competence(self, aspect: str) -> float:
        return PRIOR_COMPETENCE.get(aspect, 0.0)

    def prior_cost_ms(self, aspect: str) -> float:
        return PRIOR_COST_MS.get(aspect, 600.0)

    # ---- asking the model --------------------------------------------------------------------------------
    def _ask(self, crop, prompt: str, max_tokens: int) -> tuple[str, float, float]:
        """Return (raw answer, confidence, latency_ms). Memoised per (crop pixels, prompt)."""
        key = (hashlib.blake2b(crop.tobytes() + repr(crop.shape).encode(), digest_size=12).hexdigest(), prompt)
        if self.memoize and key in self._memo:
            self.memo_hits += 1
            return self._memo[key]
        if self.probe is not None:
            self.probe.reset()
        before = self._token_counter() if self._token_counter else 0
        start = time.perf_counter()
        raw = self.vlm.describe(crop, prompt, max_tokens)
        ms = (time.perf_counter() - start) * 1000.0
        self.real_calls += 1
        n_tokens = (self._token_counter() - before) if self._token_counter else max_tokens
        self.tokens += n_tokens
        conf = sequence_confidence(self.probe.token_probs, n_tokens) if self.probe is not None else 0.5
        result = (raw, conf, ms)
        if self.memoize:
            self._memo[key] = result
        return result

    def answer(self, region: Region, aspect: str) -> Claim:
        spec = TEMPLATES[self.style].get(aspect)
        job = f"{region.id}:{aspect}"
        if spec is None:
            return Claim(job, region.id, aspect, self.name, ABSTAIN, 0.0, raw="(unsupported aspect)")
        template, max_tokens = spec
        crop = self.board.crop(region.id, self.padding)
        raw, conf, ms = self._ask(crop, template.format(label=region.label), max_tokens)
        text = _clean(raw)
        evidence: dict[str, Any] = {"style": self.style, "padding": self.padding}
        if aspect == "color":
            names = normalize_color(text)
            value = names[0] if names else ABSTAIN
            if len(names) > 1:
                conf *= 0.85  # "white and brown": ambiguous answer
                evidence["also"] = names[1:]
        elif aspect == "caption":
            value = text
            if not _valid_caption(text):
                conf *= 0.3
        else:
            value = "none" if text.lower() in _NONE else text.lower()
        if not value:
            conf = 0.0
        return Claim(job, region.id, aspect, self.name, value, float(conf), raw=text, evidence=evidence, charged_ms=ms)

    def assess(self, region: Region, aspect: str, options: list[str], look: int) -> tuple[dict[str, float], str, float]:
        """Debate: judge the candidate answers with MY OWN model, as a belief over the options.

        The belief is the model's next-token probability for each option (no generation needed: one prefill, 1 token).
        look 2 = second look: the options are presented in REVERSED order, which cancels the well-known position bias of
        forced-choice prompts (small models tend to favour the first or the last option)."""
        if aspect == "caption" or len(options) < 2:
            return super().assess(region, aspect, options, look)
        opts = list(options) if look == 1 else list(reversed(options))
        listing = f"{opts[0]} or {opts[1]}" if len(opts) == 2 else ", ".join(opts[:-1]) + f" or {opts[-1]}"
        prompt = (f"Is the main color of this {region.label} {listing}? Answer with one word." if aspect == "color"
                  else f'Is the {aspect} of this {region.label} {listing}? Answer with one of them.')
        crop = self.board.crop(region.id, self.padding)
        key = (hashlib.blake2b(crop.tobytes() + repr(crop.shape).encode(), digest_size=12).hexdigest(), "ASSESS|" + prompt)
        if self.memoize and key in self._assess_memo:
            self.memo_hits += 1
            belief, ms = self._assess_memo[key]
        else:
            if self.probe is not None:
                self.probe.reset()
            start = time.perf_counter()
            raw = self.vlm.describe(crop, prompt, 1)
            ms = (time.perf_counter() - start) * 1000.0
            self.real_calls += 1
            self.tokens += 1
            probs = None
            if self.probe is not None and self.tokenizer is not None and self.probe.first_logits is not None:
                probs = option_probabilities(self.probe.first_logits, self.tokenizer, opts)
            if probs is None:  # ambiguous first tokens or no tokenizer: fall back to the text answer
                text = _clean(self.vlm.describe(crop, prompt, 5)).lower()
                self.real_calls += 1
                picked = next((o for o in (normalize_color(text) if aspect == "color" else []) if o in opts), None) or next(
                    (o for o in opts if o.lower() in text), None)
                probs = {o: (0.75 if o == picked else 0.25 / max(len(opts) - 1, 1)) for o in opts} if picked else uniform_belief(opts)
            belief = normalize_belief(probs, opts)
            if self.memoize:
                self._assess_memo[key] = (belief, ms)
        belief = {o: belief[o] for o in options}
        reason = "by my own reading: " + ", ".join(f"{o} {belief[o]:.2f}" for o in options)
        return belief, reason, ms
