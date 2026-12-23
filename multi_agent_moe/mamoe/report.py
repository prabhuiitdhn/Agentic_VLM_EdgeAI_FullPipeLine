"""Run results: structured report, human-readable transcript, Mermaid sequence diagram and an annotated image.

The transcript is the learning artefact of this project: read it top to bottom to SEE agents negotiate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from mamoe.claims import Claim, Decision
from mamoe.messages import Message, Perf


@dataclass
class RegionReport:
    id: int
    label: str
    bbox: tuple[float, float, float, float]
    caption: str
    synthesized: bool
    attributes: dict[str, dict[str, Any]]
    flags: list[str]
    caption_candidates: list[dict[str, Any]]


@dataclass
class Report:
    regions: list[RegionReport]
    metrics: dict[str, Any]
    transcript: list[Message] = field(repr=False, default_factory=list)
    reliability: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, with_transcript: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "regions": [r.__dict__ for r in self.regions],
            "metrics": self.metrics,
            "gate_reliability": self.reliability,
        }
        if with_transcript:
            out["transcript"] = [{"id": m.id, "from": m.sender, "to": m.recipient, "perf": m.perf.value, "topic": m.topic,
                                  "job": m.content.get("job"), "summary": describe_message(m)} for m in self.transcript]
        return out


def decision_dict(d: Decision) -> dict[str, Any]:
    return {"value": d.value, "confidence": round(d.confidence, 3), "agreement": round(d.agreement, 3), "support": d.support,
            "dissent": d.dissent, "abstained": d.abstained, "debate_rounds": d.rounds, "contested": d.contested,
            "degraded": d.degraded, "changed_their_mind": d.converted}


def describe_message(m: Message) -> str:
    c, p = m.content, m.perf
    if p is Perf.TASK:
        return f"task: aspects={c['aspects']}"
    if p is Perf.REQUEST and m.topic == "route":
        return f"route job {c['job']}" + (" (bring in another agent)" if c.get("escalate") else "")
    if p is Perf.CFP:
        return f"who can answer {c['job']}?"
    if p is Perf.BID:
        return f"{c['expert']}: competence {c['competence']:.2f}, est. cost {c['cost_ms']:.0f} ms" + (f"  ({c['note']})" if c.get("note") else "")
    if p is Perf.EXPECT:
        return f"{c['job']}: expect {c['experts']} weights {c['weights']}" + (" (extended)" if c.get("extend") else "") + (" DEGRADED" if c.get("degraded") else "")
    if p is Perf.AWARD:
        return f"{c['job']} awarded" + (" (escalation)" if c.get("escalation") else "")
    if p is Perf.INFORM and m.topic == "claim":
        cl: Claim = c["claim"]
        return f"opening claim: '{cl.value or '(abstain)'}' conf {cl.confidence:.2f} [{cl.charged_ms:.0f} ms]"
    if p is Perf.INFORM and m.topic == "no_escalation":
        return f"{c['job']}: no further agent available/affordable"
    if p is Perf.DEBATE:
        return f"{c['job']} round {c['round']}: floor open, candidates {c['candidates']}, peers {c['peers']}"
    if p is Perf.STANCE:
        b = ", ".join(f"{k} {v:.2f}" for k, v in c["belief"].items())
        return f"round {c['round']} I lean '{c['preferred']}' (belief {b}); {c['reason']}"
    if p is Perf.POSITION:
        verb = "HOLD" if c["stance"] == "HOLD" else f"CONCEDE ({c['own_claim']} -> {c['preferred']})"
        return f"round {c['round']} {verb}: now prefers '{c['preferred']}' ({max(c['belief'].values()):.2f})"
    if p is Perf.DECISION:
        d: Decision = c["decision"]
        if d.aspect == "caption":
            return f"{c['job']}: {len(d.candidates)} caption candidate(s) -> critic"
        extra = (f" converted={d.converted}" if d.converted else "") + (" CONTESTED" if d.contested else "") + (" DEGRADED" if d.degraded else "")
        return f"{c['job']} = '{d.value}' agreement {d.agreement:.2f} conf {d.confidence:.2f} rounds {d.rounds}{extra}"
    if p is Perf.FEEDBACK:
        return f"{len(c['observations'])} agreement observation(s) for gate learning"
    if p is Perf.REQUEST and m.topic == "review":
        return f"review region {c['region_id']}"
    if p is Perf.DONE:
        return f"region {c['region_id']} reviewed"
    return m.topic


def render_transcript_md(report: Report, job: Optional[str] = None, limit: Optional[int] = None) -> str:
    rows = [m for m in report.transcript if job is None or job in describe_message(m) or job in str(m.content.get("job", ""))]
    if limit:
        rows = rows[:limit]
    lines = ["| # | from | to | type | what was said |", "|---|---|---|---|---|"]
    for m in rows:
        lines.append(f"| {m.id} | {m.sender} | {m.recipient} | {m.perf.value} | {describe_message(m).replace('|', '/')} |")
    return "\n".join(lines)


def render_mermaid(report: Report, job: Optional[str] = None, limit: int = 60) -> str:
    """Mermaid sequence diagram (renders on GitHub and in VS Code's Markdown preview)."""
    rows = [m for m in report.transcript if job is None or job in str(m.content.get("job", "")) or m.perf is Perf.TASK][:limit]
    names: list[str] = []
    for m in rows:
        for n in (m.sender, m.recipient):
            if n not in names:
                names.append(n)
    safe = lambda s: re.sub(r"[^A-Za-z0-9 .,=()%'_\-]", "", s)[:70]
    lines = ["sequenceDiagram"] + [f"    participant {n.replace('@', '')}" for n in names]
    for m in rows:
        a, b = m.sender.replace("@", ""), m.recipient.replace("@", "")
        lines.append(f"    {a}->>{b}: {m.perf.value} {safe(describe_message(m))}")
    return "\n".join(lines)


def annotate(image: np.ndarray, report: Report) -> np.ndarray:
    out = image.copy()
    scale = max(0.45, min(out.shape[:2]) / 700)
    for r in report.regions:
        contested = any(a.get("contested") for a in r.attributes.values())
        colour = (0, 140, 255) if contested else (60, 200, 60)
        x1, y1, x2, y2 = (int(v) for v in r.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        tag = f"{r.id}:{r.label}"
        (tw, th), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        top = y1 - th - base - 2 if y1 - th - base - 2 >= 0 else y1
        cv2.rectangle(out, (x1, top), (x1 + tw + 4, top + th + base + 2), colour, -1)
        cv2.putText(out, tag, (x1 + 2, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out
