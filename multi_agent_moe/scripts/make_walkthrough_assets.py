"""Step-by-step walkthrough assets for ONE real run (default: venice.jpg): input -> detector -> selection -> crops + agent answers -> metrics.

    python scripts/make_walkthrough_assets.py [--image data/input_image_reference/venice.jpg] [--run outputs/venice]
Reads the report written by `python -m mamoe run ... --out outputs/venice`; writes PNGs to docs/diagrams/walkthrough/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "diagrams" / "walkthrough"
DPI = 170
PALETTE = {"vlm_fast": "#059669", "vlm_alt": "#10b981", "pixel": "#0891b2", "geometry": "#0d9488"}


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(ROOT / "data" / "input_image_reference" / "venice.jpg"))
    ap.add_argument("--run", default=str(ROOT / "outputs" / "venice"))
    a = ap.parse_args()
    img_path = Path(a.image)
    report = json.loads((Path(a.run) / f"{img_path.stem}_report.json").read_text(encoding="utf-8"))
    img = cv2.imread(str(img_path))
    OUT.mkdir(parents=True, exist_ok=True)
    h, w = img.shape[:2]

    # step 1: input
    fig, ax = plt.subplots(figsize=(10, 10 * h / w), dpi=DPI)
    ax.imshow(rgb(img))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / "walk_01_input.png")
    plt.close(fig)

    # step 2: everything the detector finds (any class, conf >= 0.3) with its score
    from mamoe import adapters

    det = adapters.load_detector(threads=4)
    import time

    det.detect(img, conf_threshold=0.3)
    t = time.perf_counter()
    found = det.detect(img, conf_threshold=0.3)
    det_ms = (time.perf_counter() - t) * 1000
    fig, ax = plt.subplots(figsize=(10, 10 * h / w), dpi=DPI)
    ax.imshow(rgb(img))
    for d in found:
        ax.add_patch(Rectangle((d.bbox.x1, d.bbox.y1), d.bbox.x2 - d.bbox.x1, d.bbox.y2 - d.bbox.y1, fill=False, ec="#f97316", lw=2))
        ax.text(d.bbox.x1 + 2, max(d.bbox.y1 - 4, 10), f"{d.label} {d.score:.2f}", color="white", fontsize=8, bbox=dict(fc="#ea580c", ec="none", pad=1))
    ax.set_title(f"YOLOX-tiny: {len(found)} detections above 0.30 in {det_ms:.0f} ms (all COCO classes)", fontsize=11, loc="left")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 0.95)
    fig.savefig(OUT / "walk_02_detector_raw.png")
    plt.close(fig)
    raw_summary = {"n": len(found), "ms": round(det_ms, 1), "labels": sorted({d.label for d in found})}

    # step 3: crops + what each agent answered
    regs = report["regions"]
    n = len(regs)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 4.6), dpi=DPI)
    axes = [axes] if n == 1 else list(axes)
    for ax, r in zip(axes, regs):
        x1, y1, x2, y2 = (int(round(v)) for v in r["bbox"])
        crop = img[max(y1, 0):y2, max(x1, 0):x2]
        ax.imshow(rgb(crop))
        ax.set_anchor("NW")
        ax.axis("off")
        c = r["attributes"].get("color", {})
        p = r["attributes"].get("position", {})
        title = f"#{r['id']} {r['label']}   {x2 - x1}x{y2 - y1}px"
        sub = (f"color: {c.get('value')}  (conf {c.get('confidence', 0):.2f}, agree {c.get('agreement', 0):.2f}"
               f"{', rounds ' + str(c.get('debate_rounds')) if c.get('debate_rounds') else ''})\nposition: {p.get('value')}")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        cap = r.get("caption", "")
        cap = (cap[:92] + "...") if len(cap) > 95 else cap
        ax.text(0, -0.04, sub + "\n\"" + cap + "\"", transform=ax.transAxes, va="top", fontsize=8.2, wrap=True)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.3, wspace=0.08)
    fig.savefig(OUT / "walk_03_crops_answers.png")
    plt.close(fig)

    # step 4: metrics of this run
    m = report["metrics"]
    fig = plt.figure(figsize=(16, 5.6), dpi=DPI)
    gs = fig.add_gridspec(1, 3, left=0.05, right=0.99, top=0.84, bottom=0.2, wspace=0.28, width_ratios=[1, 1.3, 1])
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    fig.text(0.5, 0.94, f"Metrics of this run ({img_path.name}: {n} objects, {m['jobs']} jobs)", ha="center", fontsize=15, fontweight="bold")
    es = m["expert_stats"]
    names = list(es)
    ms = [es[k]["charged_ms"] for k in names]
    b = a1.bar(names, ms, color=[PALETTE.get(k, "#64748b") for k in names])
    for r_, v in zip(b, ms):
        a1.text(r_.get_x() + r_.get_width() / 2, v + max(ms) * 0.02, f"{v:.0f} ms" if v > 5 else f"{v:.1f} ms", ha="center", fontsize=10)
    a1.set_title("Compute charged per expert", fontsize=12, fontweight="bold", loc="left")
    a1.set_ylabel("ms")
    a1.tick_params(axis="x", labelsize=9)
    a1.grid(axis="y", color="#e5e7eb")
    a1.set_axisbelow(True)
    mt = m["messages_by_type"]
    keys = sorted(mt, key=lambda k: -mt[k])
    a2.bar(keys, [mt[k] for k in keys], color="#7c3aed")
    for i, k in enumerate(keys):
        a2.text(i, mt[k] + 1, str(mt[k]), ha="center", fontsize=9)
    a2.set_title(f"{m['messages_total']} agent messages by type", fontsize=12, fontweight="bold", loc="left")
    a2.tick_params(axis="x", labelsize=8.5, rotation=35)
    a2.grid(axis="y", color="#e5e7eb")
    a2.set_axisbelow(True)
    a3.axis("off")
    cpu_cores = m["cpu_ms"] / max(m["wall_ms"], 1)
    lines = [("wall time", f"{m['wall_ms'] / 1000:.1f} s"), ("CPU time", f"{m['cpu_ms'] / 1000:.1f} s (~{cpu_cores:.1f} cores)"),
             ("memory (RSS)", f"{m['rss_mb']:.0f} MB"), ("jobs debated", f"{m['jobs_with_debate']} of {m['jobs']}"),
             ("minds changed", str(m["conversions"])), ("contested / degraded", f"{m['contested']} / {m['degraded_jobs']}"),
             ("detector", f"{raw_summary['ms']:.0f} ms ({raw_summary['n']} raw boxes)")]
    for i, (k, v) in enumerate(lines):
        a3.text(0.0, 0.95 - i * 0.135, k, fontsize=11, color="#6b7280", va="center")
        a3.text(0.48, 0.95 - i * 0.135, v, fontsize=12, fontweight="bold", va="center")
    fig.text(0.5, 0.03, "Charged ms = what each expert would cost if run alone; pixel and geometry are ~free. Measured on an i7-11850H CPU (x86), not on a phone.", ha="center", fontsize=9.5, color="#6b7280")
    fig.savefig(OUT / "walk_04_metrics.png")
    plt.close(fig)
    (OUT / "walk_summary.json").write_text(json.dumps({"detector": raw_summary}, indent=2), encoding="utf-8")
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("walk_0*.png"))), raw_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
