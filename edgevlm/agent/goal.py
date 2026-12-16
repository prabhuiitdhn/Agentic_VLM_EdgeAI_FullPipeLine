"""Goal parsing: user sentence -> structured Task (targets, unresolved phrases, aspects).

RuleGoalParser is deterministic, free (no model call) and good enough for 'find X and
describe Y' requests. LlmGoalParser is an optional upgrade that asks the VLM's language
model for JSON and falls back to the rules on any problem.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from edgevlm.core.interfaces import GoalParser, VLM
from edgevlm.core.types import Task
from edgevlm.detection.label_resolver import LabelResolver, normalize
from edgevlm.vlm.prompts import DEFAULT_ASPECTS, KNOWN_ASPECTS

_VERBS = r"(?:find|detect|locate|spot|look for|identify|count|show me|show|search for|highlight)"
_CUT = (
    r"\b(?:and\s+(?:then\s+)?(?:describe|summari[sz]e|tell|explain|report|give|say|list)"
    r"|then\b|describe\b|summari[sz]e\b|tell\b|[.;]|\bin (?:the|this) (?:image|picture|photo|scene|frame)"
    r"|\bwith\b|\bwhere\b|\bthat\b)"
)
_DETERMINERS = {"all", "the", "any", "every", "a", "an", "some", "each", "my", "these", "those", "of", "me"}
_GENERIC = {"object", "objects", "thing", "things", "everything", "anything", "item", "items", "stuff"}

_ASPECT_WORDS = {
    "color": ["color", "colour"],
    "material": ["material", "made of"],
    "condition": ["condition", "damage", "damaged", "state", "wear", "broken", "clean", "dirty"],
    "text": ["text", "brand", "label", "written", "writing", "logo"],
    "shape": ["shape"],
    "size": ["size", "big", "small", "large"],
    "position": ["position", "where", "location", "located"],
    "features": ["feature", "features", "detail", "details", "distinctive"],
}


def extract_aspects(prompt: str) -> list[str]:
    text = prompt.lower()
    found = [a for a, words in _ASPECT_WORDS.items() if any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)]
    return found or list(DEFAULT_ASPECTS)


class RuleGoalParser(GoalParser):
    def __init__(self, resolver: LabelResolver) -> None:
        self._resolver = resolver

    def parse(self, prompt: str) -> Task:
        text = prompt.lower().strip()
        targets: list[str] = []
        unresolved: list[str] = []

        match = re.search(_VERBS + r"\s+(.*)", text)
        if match:
            segment = re.split(_CUT, match.group(1))[0]
            for raw in re.split(r",|\band\b|\bor\b|&", segment):
                words = [w for w in normalize(raw).split() if w not in _DETERMINERS]
                phrase = " ".join(words)
                if not phrase or phrase in _GENERIC:
                    continue
                resolution = self._resolver.resolve(phrase)
                if resolution.labels:
                    targets.extend(l for l in resolution.labels if l not in targets)
                else:
                    unresolved.append(phrase)
        if not targets and not unresolved:
            targets = self._scan_vocabulary(text)
        return Task(prompt, targets, unresolved, extract_aspects(prompt))

    def _scan_vocabulary(self, text: str) -> list[str]:
        words = normalize(text).split()
        found: list[str] = []
        i = 0
        while i < len(words):
            for n in (2, 1):
                if i + n > len(words):
                    continue
                res = self._resolver.resolve(" ".join(words[i : i + n]))
                if res.labels and res.method in ("exact", "synonym"):
                    found.extend(l for l in res.labels if l not in found)
                    i += n
                    break
            else:
                i += 1
        return found


class LlmGoalParser(GoalParser):
    """Ask the language model for JSON; on any failure use the rule parser (graceful degradation)."""

    def __init__(self, vlm: VLM, fallback: GoalParser, vocabulary: list[str]) -> None:
        self._vlm, self._fallback, self._vocab = vlm, fallback, vocabulary

    def parse(self, prompt: str) -> Task:
        question = (
            f"User request: {prompt}\nAllowed object names: {', '.join(self._vocab[:80])}\n"
            'Reply with JSON only: {"targets": [allowed names], "unresolved": [other objects], '
            f'"aspects": [subset of {sorted(KNOWN_ASPECTS)}]}}'
        )
        try:
            raw = self._vlm.generate_text(question, max_new_tokens=80)
            blob = raw[raw.index("{") : raw.rindex("}") + 1]
            data = json.loads(blob)
            targets = [t for t in data.get("targets", []) if t in self._vocab]
            aspects = [a for a in data.get("aspects", []) if a in KNOWN_ASPECTS]
            return Task(prompt, targets, [str(u) for u in data.get("unresolved", [])], aspects or list(DEFAULT_ASPECTS))
        except (ValueError, KeyError, TypeError):
            return self._fallback.parse(prompt)
