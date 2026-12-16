"""Visual + JSON output of a run."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from edgevlm.core.types import Image, RunReport

_VERIFIED = (60, 200, 60)
_REJECTED = (60, 60, 230)
_PLAIN = (200, 160, 40)


def annotate(image: Image, report: RunReport) -> Image:
    """Boxes coloured by status; described objects are numbered like the final summary ("1:car")."""
    out = image.copy()
    number = {tuple(d.detection.bbox.to_int()): n for n, d in enumerate(report.descriptions, 1)}
    by_box = {tuple(d.detection.bbox.to_int()): d for d in report.descriptions}
    scale = max(0.45, min(out.shape[:2]) / 700)
    for det in report.detections:
        key = tuple(det.bbox.to_int())
        desc = by_box.get(key)
        colour = _PLAIN if desc is None else (_REJECTED if desc.matches_query is False else _VERIFIED)
        x1, y1, x2, y2 = key
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        tag = (f"{number[key]}:" if key in number else "") + det.label
        (tw, th), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        top = y1 - th - base - 2 if y1 - th - base - 2 >= 0 else y1  # inside the box if it touches the top edge
        cv2.rectangle(out, (x1, top), (x1 + tw + 4, top + th + base + 2), colour, -1)
        cv2.putText(out, tag, (x1 + 2, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_report(report: RunReport, image: Image, out_dir: Path, stem: str = "result") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    image_path = out_dir / f"{stem}.png"
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    cv2.imwrite(str(image_path), annotate(image, report))
    return json_path, image_path


def format_trace(report: RunReport) -> str:
    lines = ["AGENT TRACE (plan -> act -> observe):"]
    for step in report.steps:
        a = step.action
        args = ", ".join(f"{k}={v}" for k, v in a.args.items())
        status = "ok " if step.observation.ok else "ERR"
        lines.append(f"  [{step.index}] {status} {a.tool}({args})  <- {a.thought}")
        lines.append(f"        -> {step.observation.message}  ({step.elapsed_ms:.1f} ms)")
    return "\n".join(lines)
