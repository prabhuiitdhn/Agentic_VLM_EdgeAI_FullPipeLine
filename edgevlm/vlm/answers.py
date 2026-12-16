"""Cleaning of short VLM answers. Small models add punctuation, quotes and filler: normalise once here."""
from __future__ import annotations

import re
from typing import Optional

_NONE_WORDS = {"none", "nothing", "no text", "n/a", "na", "not visible", "no"}


def clean_answer(raw: str) -> str:
    text = re.sub(r"\s+", " ", (raw or "").strip())
    text = text.strip("\"'`")
    return text.rstrip(".!").strip()


def parse_yes_no(raw: str) -> Optional[bool]:
    first = re.sub(r"[^a-z ]", "", (raw or "").lower()).split()
    if not first:
        return None
    if first[0] in ("yes", "yeah", "yep"):
        return True
    if first[0] in ("no", "nope"):
        return False
    return None


def is_none_answer(cleaned: str) -> bool:
    return cleaned.lower() in _NONE_WORDS


def valid_caption(text: str, min_words: int = 3) -> bool:
    """A caption like 'Person.' or '1.' carries no information; require a short sentence."""
    words = re.findall(r"[A-Za-z]+", text or "")
    return len(words) >= min_words
