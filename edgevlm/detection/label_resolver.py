"""Map free-text words ("mug", "people", "vehicles") to the detector's closed vocabulary.

The detector only knows its label list. This resolver is the honest bridge between the
user's language and that list: exact -> synonym -> plural -> fuzzy. Anything it cannot map
is reported as *unresolved* so the agent can fall back to the VLM instead of silently
returning nothing.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

DEFAULT_SYNONYMS: dict[str, list[str]] = {
    "person": ["person", "people", "human", "humans", "pedestrian", "pedestrians", "man", "woman", "worker"],
    "car": ["car", "cars", "automobile", "sedan", "vehicle", "vehicles"],
    "truck": ["truck", "lorry", "vehicle", "vehicles"],
    "bus": ["bus", "coach", "vehicle", "vehicles"],
    "motorcycle": ["motorcycle", "motorbike", "bike", "scooter"],
    "bicycle": ["bicycle", "cycle", "bike"],
    "cup": ["cup", "mug", "glass of tea", "coffee cup"],
    "cell phone": ["phone", "mobile", "smartphone", "cellphone", "cell phone"],
    "tv": ["tv", "television", "monitor", "screen"],
    "laptop": ["laptop", "notebook", "computer"],
    "couch": ["couch", "sofa"],
    "dining table": ["table", "dining table", "desk"],
    "potted plant": ["plant", "potted plant", "houseplant"],
    "handbag": ["handbag", "purse", "bag"],
    "backpack": ["backpack", "rucksack", "bag"],
    "sports ball": ["ball", "football", "soccer ball", "basketball"],
    "traffic light": ["traffic light", "traffic signal", "signal"],
    "bottle": ["bottle", "water bottle"],
    "remote": ["remote", "remote control"],
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ses") or word.endswith("xes"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


@dataclass(frozen=True)
class Resolution:
    phrase: str
    labels: tuple[str, ...]
    method: str  # exact | synonym | fuzzy | none


class LabelResolver:
    def __init__(self, vocabulary: Sequence[str], synonyms: dict[str, list[str]] | None = None) -> None:
        self.vocabulary = list(vocabulary)
        self._vocab_set = set(self.vocabulary)
        self._alias_to_labels: dict[str, set[str]] = {}
        for label in self.vocabulary:
            self._alias_to_labels.setdefault(normalize(label), set()).add(label)
        for label, aliases in (DEFAULT_SYNONYMS if synonyms is None else synonyms).items():
            if label in self._vocab_set:
                for alias in aliases:
                    self._alias_to_labels.setdefault(normalize(alias), set()).add(label)

    def resolve(self, phrase: str) -> Resolution:
        norm = normalize(phrase)
        if not norm:
            return Resolution(phrase, (), "none")
        for candidate in (norm, singular(norm), " ".join(singular(w) for w in norm.split())):
            if candidate in self._alias_to_labels:
                labels = tuple(sorted(self._alias_to_labels[candidate]))
                method = "exact" if candidate in {normalize(v) for v in self.vocabulary} else "synonym"
                return Resolution(phrase, labels, method)
        # last word is usually the noun: "red coffee mug" -> "mug"
        words = norm.split()
        if len(words) > 1:
            tail = self.resolve(words[-1])
            if tail.labels:
                return Resolution(phrase, tail.labels, tail.method)
        close = difflib.get_close_matches(singular(norm), list(self._alias_to_labels), n=1, cutoff=0.8)
        if close:
            return Resolution(phrase, tuple(sorted(self._alias_to_labels[close[0]])), "fuzzy")
        return Resolution(phrase, (), "none")

    def resolve_many(self, phrases: Iterable[str]) -> list[Resolution]:
        return [self.resolve(p) for p in phrases]
