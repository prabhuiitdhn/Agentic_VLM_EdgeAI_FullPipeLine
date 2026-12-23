"""Critic = a reviewer that cross-checks TEXT against the fused FACTS and chooses the final caption.

Why it exists: the VLM caption and the pixel/geometry facts come from different experts, so they can contradict each other
("a red car" vs pixels say yellow). The critic scores each caption candidate:
    score = expert confidence (x0.05 if the caption is too short to be informative)
            x1.1 if it mentions the fused colour,  x0.4 if it names only other colours  (flag raised)
If no caption is usable, it synthesises one from the fused attributes (deterministic template).

Caveat: this enforces CONSISTENCY with the other experts, not truth. If the fused colour is wrong, a correct caption gets penalised.
"""
from __future__ import annotations

from typing import Optional

from mamoe.blackboard import Blackboard, Review
from mamoe.bus import Agent
from mamoe.colors import color_similarity, normalize_color
from mamoe.messages import Message, Perf


def _valid(text: str) -> bool:
    return len([w for w in text.replace(".", " ").split() if w.isalpha()]) >= 3


class Critic(Agent):
    def __init__(self, name: str, board: Blackboard, coordinator: str = "coordinator") -> None:
        super().__init__(name)
        self.board, self.coordinator = board, coordinator

    def handle(self, msg: Message) -> None:
        if not (msg.perf is Perf.REQUEST and msg.topic == "review"):
            return
        rid = msg.content["region_id"]
        region = self.board.regions[rid]
        decisions = self.board.region_decisions(rid)
        color = decisions["color"].value if "color" in decisions else None
        flags: list[str] = []
        for aspect, d in decisions.items():
            if d.contested:
                flags.append(f"{aspect} is contested (dissent: {d.dissent})")
        scored = []
        cap = decisions.get("caption")
        for cand in (cap.candidates if cap else []):
            text, score = cand["value"], cand["confidence"] if _valid(cand["value"]) else 0.05
            names = normalize_color(text)
            contradiction: Optional[str] = None
            if color and names:
                if any(color_similarity(color, n) >= 0.5 for n in names):
                    score = min(1.0, score * 1.1)
                else:
                    score *= 0.4
                    contradiction = f"caption from {cand['expert']} says {names} but fused colour is '{color}'"
            scored.append((score, cand["expert"], text, contradiction))
        scored.sort(key=lambda r: -r[0])
        synthesized = False
        if scored and scored[0][0] >= 0.1 and _valid(scored[0][2]):
            _, _, caption, contradiction = scored[0]
            if contradiction:
                flags.append(contradiction)
        else:
            synthesized = True
            parts = [color or "", region.label]
            where = decisions.get("position")
            caption = "A " + " ".join(p for p in parts if p) + (f" at the {where.value} of the image" if where and where.value else "")
            flags.append("no reliable caption from the VLM experts; synthesised from fused attributes")
        review = Review(rid, caption, synthesized, flags,
                        [{"expert": e, "text": t, "score": round(s, 3)} for s, e, t, _ in scored])
        self.board.reviews[rid] = review
        self.send(self.coordinator, Perf.DONE, "review_done", {"region_id": rid}, reply_to=msg.id)
