"""All prompt text lives here, in one place (Single Responsibility).

Design rules, each learned by measuring SmolVLM-256M on real runs (docs/interview/06_*.md):
  * ONE short natural question per fact. A JSON-schema prompt made the 256M model echo the
    template and ramble to the token limit.
  * Answers are capped to a few tokens ("one or two words"): decoding is ~40 ms/token on a CPU,
    so every extra token is user-visible latency.
  * Do NOT put the detector's label in the caption prompt (it biased the answer: "Person is blue").
  * The image is the same for every question about one crop, so the vision encoder runs once
    (feature cache in the VLM) and the extra questions are cheap.
"""
from __future__ import annotations

from typing import Optional, Sequence

CAPTION_TOKENS = 40
VERIFY_TOKENS = 3

# aspect -> (question template, max answer tokens). "position" is computed from the box, not asked.
ASPECT_QUESTIONS: dict[str, tuple[str, int]] = {
    "color": ("What is the main color of this {label}? Answer in one or two words.", 6),
    "material": ("What material does this {label} look like it is made of? Answer in one or two words.", 6),
    "condition": ("What is the condition of this {label} (for example new, worn or damaged)? Answer in one or two words.", 6),
    "text": ("What text is written on this {label}? If there is none, answer none.", 10),
    "shape": ("What is the shape of this {label}? Answer in one or two words.", 6),
    "size": ("Is this {label} small, medium or large? Answer with one word.", 3),
    "features": ("What is one distinctive feature of this {label}? Answer briefly.", 16),
}
GEOMETRIC_ASPECTS = {"position"}
DEFAULT_ASPECTS = ["color", "condition"]
KNOWN_ASPECTS = set(ASPECT_QUESTIONS) | GEOMETRIC_ASPECTS


class PromptBuilder:
    @staticmethod
    def caption_prompt(label: str, strict: bool = False) -> str:
        if strict:  # retry prompt after a too-short caption
            return f"Describe the {label} in this image in one full sentence."
        return "Describe this image in one sentence."

    @staticmethod
    def verify_prompt(label: str) -> str:
        return f"Is this a {label}? Answer yes or no."

    @staticmethod
    def aspect_question(aspect: str, label: str) -> Optional[tuple[str, int]]:
        spec = ASPECT_QUESTIONS.get(aspect)
        return (spec[0].format(label=label), spec[1]) if spec else None

    @staticmethod
    def vlm_aspects(aspects: Sequence[str]) -> list[str]:
        """Aspects that need a VLM question (position is geometric), de-duplicated, order kept."""
        seen: list[str] = []
        for aspect in aspects or DEFAULT_ASPECTS:
            if aspect in ASPECT_QUESTIONS and aspect not in seen:
                seen.append(aspect)
        return seen

    @staticmethod
    def scene_prompt(user_prompt: str) -> str:
        return (
            f"{user_prompt.strip()}\n"
            "Answer in at most two sentences. If what was asked for is not visible, say 'not visible'."
        )

    @staticmethod
    def choice_prompt(situation: str, options: Sequence[str]) -> str:
        numbered = "\n".join(f"{i}: {o}" for i, o in enumerate(options))
        return (
            "You control a vision agent. Situation:\n"
            f"{situation}\n"
            f"Choose the best next action. Options:\n{numbered}\n"
            "Reply with the option number only."
        )
