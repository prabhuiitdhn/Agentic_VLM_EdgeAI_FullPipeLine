"""Figure for the real-data result: accuracy with 95 % Wilson intervals per configuration + examples of why the pixel expert fails on real scenes.

    python scripts/make_realdata_figure.py     # -> docs/diagrams/fig12_real_data_result.png
Reads outputs/eval_coco_detector.json (python -m mamoe eval --coco --detector) and the cached COCO images (python -m mamoe dataset build).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_report_figures import C, GRID, INK, MUTED, save  # noqa: E402
from mamoe import realdata  # noqa: E402
from mamoe.config import load_config  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> int:
    data = json.loads((ROOT / "outputs" / "eval_coco_detector.json").read_text(encoding="utf-8"))
    res, det = data["results"], data.get("detector") or {}
    n = next(iter(res.values()))["n"]
    names = {"vlm_fast only": "vlm_fast alone", "vlm_alt only": "vlm_alt alone", "pixel only": "pixel alone", "dense ensemble": "all 3 experts, vote",
             "MoE top-2 STATIC gate": "top-2 static gate + debate", "MoE top-2 INPUT-AWARE gate": "top-2 input-aware + debate",
             "MoE top-2 INPUT-AWARE, vote only": "top-2 input-aware, vote only", "MoE top-1 INPUT-AWARE": "top-1 input-aware",
             "MoE top-2 INPUT-AWARE+learn": "top-2 + debate + gate learning"}
    order = ["vlm_fast only", "vlm_alt only", "dense ensemble", "MoE top-2 INPUT-AWARE, vote only", "MoE top-2 INPUT-AWARE+learn", "MoE top-2 STATIC gate",
             "MoE top-2 INPUT-AWARE gate", "MoE top-1 INPUT-AWARE", "pixel only"]
    fig = plt.figure(figsize=(16, 9), dpi=200)
    gs = fig.add_gridspec(1, 2, left=0.17, right=0.985, top=0.84, bottom=0.17, wspace=0.12, width_ratios=[1.0, 1.05])
    a1 = fig.add_subplot(gs[0])
    fig.text(0.5, 0.93, f"Real open-source images (COCO val2017, N = {n}): the mixture is WORSE than its best expert", ha="center", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.5, 0.885, f"boxes from the real YOLOX detector (recall {det.get('detector_recall', '–')}) · colour label = what human COCO captions say (silver standard) · 95 % Wilson intervals",
             ha="center", fontsize=11.5, color=MUTED)
    ys = list(range(len(order)))[::-1]
    for y, k in zip(ys, order):
        r = res[k]
        acc = r["accuracy"]
        lo, hi = wilson(round(acc * n), n)
        col = C["vlm"] if "vlm_" in k else (C["pixel"] if k == "pixel only" else (C["out"] if k == "dense ensemble" else C["mod"]))
        a1.barh(y, acc, color=col, height=0.62)
        a1.plot([lo, hi], [y, y], color=INK, lw=2)
        a1.text(1.02, y, f"{acc:.2f}", va="center", fontsize=11.5, fontweight="bold")
    a1.set_yticks(ys, [names[k] for k in order], fontsize=11)
    a1.set_xlim(0, 1.12)
    a1.set_xlabel("accuracy (colour of the object)", fontsize=11)
    a1.grid(axis="x", color=GRID)
    a1.set_axisbelow(True)
    a1.axvline(res["vlm_fast only"]["accuracy"], color=C["vlm"], ls="--", lw=1.3)
    a1.text(0.5, -0.17, "vs vlm_fast alone: every top-2 mixture p < 0.01 (exact McNemar);\nall-3 vote 0.97 vs 0.93 is NOT significant (p = 0.5).\n"
                        "Debate vs vote-only, same gate: 8 items lost, 1 gained (p = 0.04).", transform=a1.transAxes, ha="center", fontsize=9.3, color=C["bad"])
    # right: why the pixel expert fails
    cfg = load_config(str(ROOT / "configs" / "default.yaml")).dataset
    items = {f"{i['category']} #{i['ann_id']}": i for i in realdata.load_sample(cfg)}
    wrong = [(it, r["predicted"]) for it, r in zip([x["item"] for x in res["pixel only"]["rows"]], res["pixel only"]["rows"]) if not r["correct"] and it in items]
    pick = []
    for want in ("blue", "gray", "black", "brown"):
        pick += [w for w in wrong if w[1] == want][:2]
    pick = pick[:8]
    sub = gs[1].subgridspec(2, 4, wspace=0.06, hspace=0.35)
    fig.text(0.72, 0.84, "Why the pixel expert fails on real scenes: the box contains the background", ha="center", fontsize=12.5, fontweight="bold", color=C["pixel"])
    for i, (it, pred) in enumerate(pick):
        ax = fig.add_subplot(sub[i // 4, i % 4])
        s = items[it]
        x, y, w, h = (int(v) for v in s["bbox"])
        ax.imshow(cv2.cvtColor(s["image"][y:y + h, x:x + w], cv2.COLOR_BGR2RGB))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"label: {s['color']}\npixel said: {pred}", fontsize=9.5, color=C["bad"], fontweight="bold")
    fig.text(0.77, 0.05, "Its competence prior (0.85) was set on synthetic and clean items,\nso the gate puts it in every top-2 pair. Its confidence is\nuninformative: 0.72 when right, 0.67 when wrong.", ha="center", fontsize=9.5, color=MUTED)
    save(fig, "fig12_real_data_result")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
