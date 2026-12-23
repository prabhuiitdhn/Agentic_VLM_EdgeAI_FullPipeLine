"""One image: the skill set + measured proof points for staff-level machine-vision / VLM / edge-AI roles. For LinkedIn / portfolio / README.

    python scripts/make_skills_card.py      # -> docs/diagrams/skills_card.png  (3200 x 1800)
Only skills exercised in this repository are listed; the numbers are the measured ones from docs/ and outputs/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_report_figures import C, INK, MUTED, canvas, save  # noqa: E402

GROUPS = [
    ("PERCEPTION /\nMACHINE VISION", C["detect"], ["Object detection: YOLOX, decode + NMS", "OpenCV, HSV colour analysis", "Camera / frame pipelines", "Robustness: dark, fog, blur tests"]),
    ("VLM /\nMULTIMODAL", C["vlm"], ["SmolVLM-256M, ONNX KV-cache decoding", "Token-probability confidence", "Calibration, hallucination analysis", "Forced-choice probing, bias control"]),
    ("AGENTIC AI", C["mod"], ["Multi-agent debate, mixture of experts", "Contract-net routing, blackboard", "Belief revision (log-opinion pooling)", "Planner, tools, critic, moderator"]),
    ("EDGE /\nON-DEVICE", C["route"], ["ONNX Runtime, int8 / q4 quantisation", "Latency budgets, graceful degradation", "Memory + thread-scaling profiling", "C++17 runtime, phone / ARM path"]),
    ("ENGINEERING\nJUDGEMENT", C["pixel"], ["Real COCO eval, McNemar, ablations", "Error overlap, cost-accuracy trade-offs", "Observability, 80+ unit tests", "Found and fixed a state-leak bug"]),
]
PROOF = [
    ("−39 %", "RAM by sharing identical VLM\nweights (1981 → 1201 MB)"),
    ("3.5×", "faster decode, q4 vs fp32\n(11.7 vs 41.4 ms / token)"),
    ("20–40 ms", "YOLOX-tiny detector per frame\n(laptop CPU)"),
    ("181 msgs", "agent messages, 4-object scene,\nrouter → debate → decision"),
    ("0.63 vs 0.93", "debate mixture vs best single VLM\non real COCO images: reported honestly"),
    ("8 yrs", "machine vision / perception,\nnow on-device VLM systems"),
]
ROLES = ["Staff Machine Vision Engineer", "Staff Perception Engineer", "Forward Deployed Engineer, Edge AI", "Multimodal / VLM Engineer", "On-device ML Engineer"]
KEYWORDS = ("computer vision · machine vision · perception · object detection · VLM · multimodal · agentic AI · multi-agent systems · mixture of experts · edge AI · on-device ML · "
            "ONNX Runtime · model quantization · latency optimisation · model deployment · C++ · Python · OpenCV · evaluation · calibration")


def main() -> int:
    fig, ax = canvas()
    ax.add_patch(FancyBboxPatch((0, 46.2), 100, 10.05, boxstyle="square,pad=0", fc="#1e293b", ec="none", zorder=1))
    ax.add_patch(FancyBboxPatch((0, 46.2), 100, 0.5, boxstyle="square,pad=0", fc="#14b8a6", ec="none", zorder=2))
    ax.text(2.2, 52.6, "Staff Machine Vision · VLM · Edge-AI Engineer", fontsize=29, fontweight="bold", color="white", va="center", zorder=3)
    ax.text(2.2, 49.2, "On-device multi-agent vision-language systems: detector → router → debating VLM agents → decision with uncertainty,", fontsize=13, color="#cbd5e1", va="center", zorder=3)
    ax.text(2.2, 47.4, "running on a CPU under a latency budget   ·   targeting European startups and high-growth India startups", fontsize=13, color="#5eead4", va="center", zorder=3)

    ax.text(2.2, 43.9, "SKILL STACK  (each skill exercised and measured in a working project)", fontsize=13, fontweight="bold", color=INK)
    top, h, gap = 42.2, 6.3, 0.75
    for i, (title, color, items) in enumerate(GROUPS):
        y = top - h - i * (h + gap)
        ax.add_patch(FancyBboxPatch((2.2, y), 60.6, h, boxstyle="round,pad=0,rounding_size=0.8", fc=color, ec="none", alpha=0.09, zorder=1))
        ax.add_patch(FancyBboxPatch((2.2, y), 0.8, h, boxstyle="square,pad=0", fc=color, ec="none", zorder=2))
        ax.text(4.0, y + h / 2, title, fontsize=10.6, fontweight="bold", color=color, va="center", linespacing=1.2, zorder=3)
        for j, t in enumerate(items):
            cx = 19.5 + (j % 2) * 21.6
            cy = y + h * (0.70 if j < 2 else 0.30)
            ax.text(cx, cy, "▸ " + t, fontsize=9.6, color=INK, va="center", zorder=3)

    ax.add_patch(FancyBboxPatch((65, 8.2), 33, 35.2, boxstyle="round,pad=0,rounding_size=1.2", fc="#f1f5f9", ec="none", zorder=1))
    ax.text(66.6, 41.4, "MEASURED PROOF", fontsize=13, fontweight="bold", color=INK, zorder=2)
    for i, (big, small) in enumerate(PROOF):
        cx = 66.6 + (i % 2) * 15.9
        cy = 36.4 - (i // 2) * 10.6
        ax.text(cx, cy, big, fontsize=19, fontweight="bold", color=C["route"], va="center", zorder=2)
        ax.text(cx, cy - 3.6, small, fontsize=8.4, color=MUTED, va="center", zorder=2, linespacing=1.3)

    ax.text(2.2, 7.9, "TARGET ROLES", fontsize=12, fontweight="bold", color=INK)
    ax.text(2.2, 5.5, "   ·   ".join(ROLES), fontsize=11.2, color=C["mod"], fontweight="bold", va="center")
    ax.text(2.2, 3.4, "SEARCH KEYWORDS:  " + KEYWORDS, fontsize=7.9, color=INK, va="center", wrap=True)
    ax.text(2.2, 0.8, "Measured on one x86 laptop CPU (i7-11850H); phone numbers are assumptions until measured.   github.com/prabhuiitdhn/Agentic_VLM_EdgeAI_FullPipeLine",
            fontsize=8.2, color=MUTED, style="italic")
    save(fig, "skills_card")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
