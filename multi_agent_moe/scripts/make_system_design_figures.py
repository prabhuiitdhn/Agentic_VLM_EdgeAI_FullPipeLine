"""System-design figures: (10) phone-app architecture, (11) capacity: footprint, latency per tier, per-image runs. Numbers are measured
(outputs/venice*, model file sizes) or clearly marked ASSUMED.

    python scripts/make_system_design_figures.py     # -> docs/diagrams/fig10_*.png, fig11_*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_report_figures import C, GRID, INK, MUTED, arrow, box, canvas, group, save  # noqa: E402

# model file sizes in MB, read from models/ (see docs/BENCHMARKS.md); config B = fp32 vision + int8 embed + q4 decoder
SIZES = {"vision encoder (fp32)": 357.0, "decoder (q4)": 82.6, "embed (int8)": 27.1, "YOLOX-tiny detector": 19.3}


def fig_phone_architecture():
    fig, ax = canvas()
    group(ax, 1, 9, 74, 44, "PHONE  —  everything runs on-device, offline, no image leaves the device", C["vlm"])
    # UI row
    box(ax, 3, 43, 22, 7, "Camera preview", "CameraX / AVFoundation", C["input"], 11, 8.5)
    box(ax, 27, 43, 22, 7, "Tap · Analyze", "user chooses the tier", C["input"], 11, 8.5)
    box(ax, 51, 43, 22, 7, "Result cards", "boxes · caption · CONTESTED badge", C["input"], 11, 8.5)
    # services row
    box(ax, 3, 31, 22, 8.5, "Frame scheduler", "newest frame wins\nthermal-aware fps", C["warn"], 11, 8.5)
    box(ax, 27, 31, 22, 8.5, "Perception service", "YOLOX-tiny · tracker\ntemporal cache", C["detect"], 11, 8.5)
    box(ax, 51, 31, 22, 8.5, "Agent runtime", "router · experts · moderator\nDeadline budget", C["mod"], 11, 8.5)
    arrow(ax, (14, 43), (14, 39.6), "frames", fs=8.5, off=(3.5, 0))
    arrow(ax, (25, 35.2), (27, 35.2))
    arrow(ax, (49, 35.2), (51, 35.2))
    arrow(ax, (62, 39.6), (62, 43), "answers", fs=8.5, off=(3.8, 0))
    arrow(ax, (38, 43), (38, 39.6), "tier", fs=8.5, off=(2.5, 0), color=C["route"])
    # model manager
    box(ax, 3, 19.5, 70, 8, "Model manager  ·  ONNX Runtime Mobile sessions", "weights loaded ONCE, shared by both VLM agents (RSS 1981 → 1201 MB) · lazy load · unload on memory pressure · warm-up\nexecution provider: XNNPACK CPU / NNAPI / CoreML  (not yet measured on a phone)", C["route"], 11, 8.2)
    arrow(ax, (38, 31), (38, 27.6), style="<|-|>")
    arrow(ax, (62, 31), (62, 27.6), style="<|-|>")
    # bundle
    box(ax, 3, 10.5, 70, 6.2, "Model bundle on disk ≈ 486 MB", "YOLOX-tiny 19 MB · vision encoder fp32 357 MB · embed int8 27 MB · decoder q4 83 MB   (smaller vision encoder = biggest open item)", C["out"], 11, 8.2)
    arrow(ax, (38, 19.5), (38, 16.8))
    # platform signals
    group(ax, 78, 28, 21, 25, "PLATFORM SIGNALS", C["warn"])
    for i, t in enumerate(("thermal state", "battery / charging", "memory pressure", "camera stalls")):
        ax.text(80, 46.5 - i * 4.2, "• " + t, fontsize=9.5, color=INK, va="center")
    ax.text(80, 29.7, "→ lower budget, fps, k", fontsize=8.8, color=C["warn"], style="italic")
    arrow(ax, (78, 40), (73, 36), "", color=C["warn"], ls="--")
    # cloud side
    group(ax, 78, 9, 21, 16.5, "OPTIONAL BACKEND", C["infra"])
    for i, t in enumerate(("model bundles: versioned,\nchecksummed, delta", "remote config (λ, k, budget)", "aggregate telemetry only", "opt-in cloud VLM fallback")):
        ax.text(79.3, 21.5 - i * 3.4, "• " + t, fontsize=8.3, color=INK, va="center", linespacing=1.15)
    arrow(ax, (78, 15), (73, 13.5), "", color=C["infra"], ls="--")
    # tiers
    ax.text(2, 6.3, "THREE TIERS  (the main design decision: do not pay for a debate when a detector is enough)", fontsize=11.5, fontweight="bold", color=INK)
    tiers = [("LIVE", "detector + tracker + cache", "20–40 ms / frame (laptop)", C["detect"]),
             ("TAP", "1 VLM agent + geometry", "≈ 1.0–1.5 s / object (laptop, derived)", C["vlm"]),
             ("DEEP", "full mixture + debate (≤ 4 objects)", "≈ 3.4–4.4 s / object (laptop, measured)", C["mod"])]
    for i, (t, d, m, c) in enumerate(tiers):
        x = 2 + i * 33
        box(ax, x, 0.8, 31, 4.6, f"{t}  ·  {d}", m, c, 10.5, 8.6)
    save(fig, "fig10_phone_app_architecture")


def fig_capacity():
    fig = plt.figure(figsize=(16, 9), dpi=200)
    gs = fig.add_gridspec(1, 3, left=0.055, right=0.985, top=0.83, bottom=0.17, wspace=0.3, width_ratios=[1, 1.05, 1.1])
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    fig.text(0.5, 0.93, "Capacity maths for the phone design — measured on an x86 laptop CPU; phone numbers are ASSUMED until measured", ha="center", fontsize=16, fontweight="bold")
    before = json.loads((ROOT / "outputs" / "venice_before_sharing" / "venice_report.json").read_text(encoding="utf-8"))["metrics"] if (ROOT / "outputs" / "venice_before_sharing" / "venice_report.json").exists() else None
    after = json.loads((ROOT / "outputs" / "venice" / "venice_report.json").read_text(encoding="utf-8"))["metrics"] if (ROOT / "outputs" / "venice" / "venice_report.json").exists() else None
    # A: footprint
    cols = [C["vlm"], C["route"], C["pixel"], C["detect"]]
    bottom = 0
    for (k, v), c in zip(SIZES.items(), cols):
        a1.bar(["disk\n(model bundle)"], [v], bottom=bottom, color=c, width=0.5, label=f"{k} {v:.0f} MB")
        if v > 30:
            a1.text(0, bottom + v / 2, f"{v:.0f}", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        bottom += v
    a1.text(0, bottom + 25, f"{bottom:.0f} MB", ha="center", fontsize=12, fontweight="bold")
    if before and after:
        a1.bar(["RAM (RSS)\n2 copies"], [before["rss_mb"]], color=C["bad"], width=0.5)
        a1.bar(["RAM (RSS)\nshared"], [after["rss_mb"]], color=C["ok"], width=0.5)
        a1.text(1, before["rss_mb"] + 25, f"{before['rss_mb']:.0f} MB", ha="center", fontsize=12, fontweight="bold")
        a1.text(2, after["rss_mb"] + 25, f"{after['rss_mb']:.0f} MB", ha="center", fontsize=12, fontweight="bold")
    a1.axhline(1000, color=INK, ls="--", lw=1.3)
    a1.text(-0.4, 1030, "ASSUMED app budget ≈ 1 GB", ha="left", fontsize=9.5, color=INK)
    a1.set_ylim(0, 2300)
    a1.set_ylabel("MB")
    a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    a1.set_title("A. Footprint: disk and RAM", fontsize=12.5, fontweight="bold", loc="left")
    a1.grid(axis="y", color=GRID)
    a1.set_axisbelow(True)
    a1.text(0.5, -0.2, "identical weights loaded once: RSS −39 %,\nidentical answers (Python+torch overhead\nincluded; a native ORT-mobile app is lower, unmeasured)", transform=a1.transAxes, ha="center", fontsize=8.5, color=MUTED)
    # B: latency by tier
    tiers = ["LIVE\nper frame", "TAP\nper object", "DEEP\nper object"]
    lo = [20, 1000, 3400]
    hi = [40, 1500, 4400]
    a2.bar(tiers, hi, color=[C["detect"], C["vlm"], C["mod"]], width=0.55)
    for i, (l, h) in enumerate(zip(lo, hi)):
        a2.text(i, h * 1.12, (f"{l}–{h} ms" if l != h else f"{h} ms"), ha="center", fontsize=11.5, fontweight="bold")
    a2.set_yscale("log")
    a2.set_ylim(10, 10000)
    a2.set_ylabel("ms (log scale)")
    a2.set_title("B. Latency per tier (laptop CPU)", fontsize=12.5, fontweight="bold", loc="left")
    a2.grid(axis="y", color=GRID)
    a2.set_axisbelow(True)
    a2.text(0.5, -0.24, "LIVE: detector measured 20–40 ms\nTAP: derived = vision 0.6–1.1 s + prefill 0.05–0.11 s + ~25 tokens × 6–12 ms\nDEEP: measured, 3 jobs per object (see C)\nPhone ASSUMED 2–4× slower → TAP 2–6 s:\nmust be async with a progressive UI", transform=a2.transAxes, ha="center", fontsize=8.3, color=MUTED)
    # C: per-image measured runs
    runs = []
    for stem, lab in (("Venice-2023-Rialto-Bridge-001109-Hybris", "Rialto"), ("venice-canals-italy-free-photo", "canal"), ("venice", "gondola")):
        p = ROOT / "outputs" / "venice" / f"{stem}_report.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            runs.append((f"{lab}\n{len(d['regions'])} objects", d["metrics"]))
    if runs:
        xs = range(len(runs))
        a3.bar([i - 0.2 for i in xs], [m["wall_ms"] / 1000 for _, m in runs], 0.38, color=C["route"], label="wall time (s)")
        a3.bar([i + 0.2 for i in xs], [m["cpu_ms"] / 1000 for _, m in runs], 0.38, color=C["bad"], label="CPU time (s)")
        for i, (_, m) in enumerate(runs):
            a3.text(i - 0.2, m["wall_ms"] / 1000 + 1, f"{m['wall_ms'] / 1000:.1f}", ha="center", fontsize=10)
            a3.text(i + 0.2, m["cpu_ms"] / 1000 + 1, f"{m['cpu_ms'] / 1000:.0f}\n({m['cpu_ms'] / m['wall_ms']:.1f} cores)", ha="center", fontsize=9)
        a3.set_xticks(list(xs), [r[0] for r in runs])
        a3.legend(frameon=False, fontsize=10, loc="upper left")
        a3.set_ylim(0, max(m["cpu_ms"] for _, m in runs) / 1000 * 1.25)
    a3.set_title("C. Your 3 Venice photos, DEEP tier, 4 threads", fontsize=12.5, fontweight="bold", loc="left")
    a3.grid(axis="y", color=GRID)
    a3.set_axisbelow(True)
    a3.text(0.5, -0.2, "CPU time ≈ 4 cores for the whole run: on a phone\nthat is battery and thermal cost, so DEEP runs on demand\nor while charging, not continuously", transform=a3.transAxes, ha="center", fontsize=8.5, color=MUTED)
    save(fig, "fig11_capacity")


def main() -> int:
    fig_phone_architecture()
    fig_capacity()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
