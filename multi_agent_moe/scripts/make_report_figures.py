"""Draw every figure of the multi-agent MoE guide (PNG, 200 dpi). Charts read the REAL evaluation outputs; nothing is invented.

    python scripts/make_report_figures.py            # -> docs/diagrams/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mamoe.beliefs import revise  # noqa: E402

OUT = ROOT / "docs" / "diagrams"
DPI = 200
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
C = {"input": "#2563eb", "detect": "#ea580c", "route": "#7c3aed", "vlm": "#059669", "pixel": "#0891b2", "geom": "#0d9488",
     "mod": "#dc2626", "critic": "#b45309", "out": "#475569", "infra": "#9ca3af", "ok": "#16a34a", "warn": "#d97706", "bad": "#dc2626"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})


def canvas():
    fig = plt.figure(figsize=(16, 9), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56.25)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub="", color=C["out"], fs=12, subfs=9.5, text="white", alpha=1.0, z=3, lw=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.1", fc=color, ec="white" if lw == 0 else color, lw=lw, alpha=alpha, zorder=z))
    cy = y + h / 2 + (0.9 if sub else 0)
    ax.text(x + w / 2, cy, title, ha="center", va="center", color=text, fontsize=fs, fontweight="bold", zorder=z + 1)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.5, sub, ha="center", va="center", color=text, fontsize=subfs, zorder=z + 1, linespacing=1.25)


def group(ax, x, y, w, h, label, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.4", fc=color, ec=color, lw=1.6, alpha=0.10, zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.4", fc="none", ec=color, lw=1.6, ls="--", zorder=2))
    ax.text(x + 1.2, y + h - 1.6, label, ha="left", va="center", color=color, fontsize=11, fontweight="bold", zorder=2)


def arrow(ax, p1, p2, text="", color=INK, lw=2.0, rad=0.0, ls="-", fs=9, off=(0, 1.0), style="-|>", z=5, tc=None):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0), zorder=z)
    if text:
        ax.text((p1[0] + p2[0]) / 2 + off[0], (p1[1] + p2[1]) / 2 + off[1], text, ha="center", va="center", fontsize=fs, color=tc or color, zorder=z + 1,
                bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("wrote", p.name)


# ------------------------------------------------------------------ 1. architecture
def fig_architecture():
    fig, ax = canvas()
    # row A: perception (left -> right)
    box(ax, 1.5, 42, 14, 11, "Camera / image", "BGR frame", C["input"])
    box(ax, 21, 42, 19, 11, "Detector", "YOLOX-tiny · ONNX\n≈ 20 ms on CPU", C["detect"])
    box(ax, 46, 42, 22, 11, "Regions", "top-N by score × √area\n+ crop per object", C["detect"])
    box(ax, 74, 42, 24, 11, "Coordinator", "1 job per region × aspect\n(color, position, size …)", C["route"])
    for a, b in ((15.5, 21), (40, 46), (68, 74)):
        arrow(ax, (a, 47.5), (b, 47.5))
    # row B: decision layer (right -> left)
    box(ax, 80, 22, 18, 14, "Router (gate)", "contract net:\nCFP → BID → AWARD\ntop-k by competence ÷ cost", C["route"], subfs=9)
    arrow(ax, (86, 42), (86, 36.4), "REQUEST", fs=9, off=(6, 0))
    group(ax, 25, 18.5, 50, 22, "EXPERTS  (independent agents)", C["vlm"])
    box(ax, 27, 27, 21, 9, "vlm_fast", "SmolVLM-256M · prompt A", C["vlm"], 11, 8.5)
    box(ax, 51, 27, 21, 9, "vlm_alt", "SmolVLM-256M · prompt B, +10 % crop", C["vlm"], 11, 8.5)
    box(ax, 27, 20, 21, 5.6, "pixel", "HSV colour statistics", C["pixel"], 11, 8.5)
    box(ax, 51, 20, 21, 5.6, "geometry", "exact box position / size", C["geom"], 11, 8.5)
    arrow(ax, (48, 31.5), (51, 31.5), style="<|-|>", lw=1.6, color=C["mod"])
    arrow(ax, (37.5, 27), (37.5, 25.6), style="<|-|>", lw=1.6, color=C["mod"])
    arrow(ax, (61.5, 27), (61.5, 25.6), style="<|-|>", lw=1.6, color=C["mod"])
    ax.text(73.8, 38.6, "STANCE messages go peer-to-peer (red)", ha="right", va="center", fontsize=9, color=C["mod"], style="italic")
    arrow(ax, (80, 29), (75, 29), "AWARD", fs=9, off=(0, 1.3))
    box(ax, 1.5, 22, 19, 14, "Moderator", "reads opening claims\nopens the DEBATE floor\nconsensus · juror · contested", C["mod"], subfs=9)
    arrow(ax, (25, 26), (20.5, 26), "claims /\npositions", fs=8.5, off=(0, 3.2), color=C["mod"])
    # row C
    box(ax, 1.5, 8, 19, 9, "Critic", "picks / merges the caption", C["critic"], 11.5, 9)
    arrow(ax, (11, 22), (11, 17.2), "DECISION", fs=9, off=(5.5, 0))
    box(ax, 27, 8, 23, 9, "Report", "value · confidence · agreement\ndissent · contested · degraded", C["out"], 11.5, 8.5)
    box(ax, 56, 8, 19, 9, "Usage log", "per-expert compute, load,\nCPU/RSS, messages", C["out"], 11.5, 8.5)
    box(ax, 81, 8, 17, 9, "Annotated image", "+ transcript + Mermaid", C["out"], 11.5, 8.5)
    arrow(ax, (20.5, 12.5), (27, 12.5))
    arrow(ax, (50, 12.5), (56, 12.5))
    arrow(ax, (75, 12.5), (81, 12.5))
    # infra strip
    group(ax, 1.5, 0.8, 97, 5.2, "", C["infra"])
    for i, (t, s) in enumerate((("Blackboard", "shared image · crops"), ("Message bus", "FIFO · full transcript"), ("Deadline", "latency budget · degrade"), ("Reliability", "gate learns from agreement"))):
        x = 4 + i * 24
        ax.text(x, 3.4, t, fontsize=10.5, fontweight="bold", color=INK, va="center")
        ax.text(x + 9.5, 3.4, s, fontsize=9, color=MUTED, va="center")
    save(fig, "fig01_architecture")


# ------------------------------------------------------------------ 2. sequence diagram (real run)
def fig_sequence():
    fig, ax = canvas()
    cols = {"coordinator": 20, "router": 36, "pixel": 52, "vlm_fast": 68, "moderator": 87}
    colr = {"coordinator": C["route"], "router": C["route"], "pixel": C["pixel"], "vlm_fast": C["vlm"], "moderator": C["mod"]}
    for n, x in cols.items():
        box(ax, x - 7, 50, 14, 4.6, n, "", colr[n], 11)
        ax.plot([x, x], [49.6, 2.5], color=colr[n], lw=1.4, ls=(0, (4, 3)), zorder=1)
    bands = [(47.6, 36.0, "1 CONTRACT NET", C["route"]), (35.0, 22.5, "2 AWARD & OPENING CLAIMS", C["out"]), (22.0, 14.3, "3 DEBATE", C["mod"]),
             (13.8, 9.4, "4 POSITIONS", C["mod"]), (8.0, 2.6, "5 DECIDE", C["ok"])]
    for y1, y2, lab, c in bands:
        ax.add_patch(FancyBboxPatch((0.6, y2), 98.8, y1 - y2, boxstyle="round,pad=0,rounding_size=0.8", fc=c, ec="none", alpha=0.07, zorder=0))
        ax.text(1.2, y1 - 0.9, lab, fontsize=8.5, fontweight="bold", color=c, va="center")

    def msg(y, a, b, text, color=INK, rad=0.0):
        xa, xb = cols[a], cols[b]
        arrow(ax, (xa, y), (xb, y), lw=1.8, color=color, rad=rad)
        ax.text((xa + xb) / 2, y + 0.3, text, ha="center", va="bottom", fontsize=8.6, color=color, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.9), zorder=7)

    msg(45.2, "coordinator", "router", "REQUEST  route job 4:color (red car)")
    msg(42.8, "router", "pixel", "CFP  who can answer?", C["route"])
    msg(41.0, "router", "vlm_fast", "CFP  who can answer?", C["route"])
    msg(39.0, "pixel", "router", "BID  competence 0.85 · ≈5 ms", C["pixel"])
    msg(37.3, "vlm_fast", "router", "BID  competence 0.70 · ≈600 ms", C["vlm"])
    msg(33.6, "router", "moderator", "EXPECT  {pixel, vlm_fast} + trust weights", C["route"])
    msg(31.6, "router", "pixel", "AWARD", C["route"])
    msg(30.0, "router", "vlm_fast", "AWARD", C["route"])
    msg(25.9, "pixel", "moderator", "INFORM  opening claim 'blue' (pixel share red 24 % · blue 28 %)", C["pixel"])
    msg(24.2, "vlm_fast", "moderator", "INFORM  opening claim 'red'", C["vlm"])
    ax.text(97, 23.2, "no consensus → open the floor", ha="right", fontsize=8.6, color=C["mod"], fontweight="bold")
    msg(20.9, "moderator", "pixel", "DEBATE  candidates [red, blue]", C["mod"])
    msg(19.2, "moderator", "vlm_fast", "DEBATE  candidates [red, blue]", C["mod"])
    msg(17.6, "pixel", "vlm_fast", "STANCE  'I lean blue' (red 0.46 · blue 0.54)", C["pixel"])
    msg(15.6, "vlm_fast", "pixel", "STANCE  'I lean red' (red 0.88 · blue 0.12)", C["vlm"])
    msg(12.6, "pixel", "moderator", "POSITION  CONCEDE blue → red   (0.57)", C["pixel"])
    msg(10.8, "vlm_fast", "moderator", "POSITION  HOLD red   (0.80)", C["vlm"])
    msg(5.0, "moderator", "coordinator", "DECISION  red · agreement 1.00 · confidence 0.68 · rounds 1 · converted [pixel]", C["ok"])
    ax.text(50, 0.7, "Real run: python -m mamoe run --image image_2.jpg --detect  (job 4:color, red car).  Opening claim of pixel inferred from its stance; all other values are logged.",
            ha="center", fontsize=8.5, color=MUTED, style="italic")
    save(fig, "fig02_debate_sequence")


# ------------------------------------------------------------------ 3. moderator flowchart
def diamond(ax, cx, cy, w, h, text, color=C["warn"], fs=9.3):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], closed=True, fc=color, ec="white", lw=1.5, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color="white", fontweight="bold", zorder=4, linespacing=1.2)


def capsule(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2", fc=color, ec="white", zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color="white", fontweight="bold", zorder=4, linespacing=1.2)


def fig_flow():
    fig, ax = canvas()
    # top row (left -> right): the cheap paths and round 1
    box(ax, 1, 40, 13, 9, "Opening", "claims arrive\n(independent)", C["out"], 11, 9)
    diamond(ax, 27, 44.5, 19, 12, "agree ≥ 0.6 and\nmean conf ≥ 0.45 ?")
    diamond(ax, 49, 44.5, 19, 12, "time left\n≥ 400 ms ?")
    box(ax, 61, 39.5, 16, 10, "ROUND 1", "open the floor: each agent\nassesses candidates with\nits OWN knowledge → STANCE", C["mod"], 11, 7.8)
    diamond(ax, 89, 44.5, 19, 12, "all prefer the\nsame candidate ?")
    arrow(ax, (14, 44.5), (17.5, 44.5))
    arrow(ax, (36.5, 44.5), (39.5, 44.5), "no", fs=9, off=(0, 1.3), color=C["bad"])
    arrow(ax, (58.5, 44.5), (61, 44.5), "yes", fs=9, off=(0, 1.3), color=C["ok"])
    arrow(ax, (77, 44.5), (79.5, 44.5))
    capsule(ax, 17, 29.5, 20, 5.5, "DECIDE\n(cheap path, no debate)", C["ok"])
    arrow(ax, (27, 38.5), (27, 35.2), "yes", fs=9, off=(2, 0), color=C["ok"])
    capsule(ax, 39, 29.5, 20, 5.5, "DECIDE + flag 'degraded'\n(no time to debate)", C["warn"])
    arrow(ax, (49, 38.5), (49, 35.2), "no", fs=9, off=(2, 0), color=C["bad"])
    capsule(ax, 77, 52.2, 22, 3.8, "DECIDE (converted = who changed mind)", C["ok"])
    arrow(ax, (89, 50.5), (89, 52.2), "yes", fs=9, off=(2.2, 0), color=C["ok"])
    # bottom row (right -> left): round 2, juror, pooling
    arrow(ax, (89, 38.5), (89, 25.2), "no", fs=9, off=(2, 0), color=C["bad"])
    box(ax, 77, 14, 22, 11, "ROUND 2: second look", "new evidence: inner 70 % of the\ncrop; options in REVERSED order\n(cancels position bias)", C["mod"], 11, 8)
    diamond(ax, 62, 19.5, 17, 11, "consensus ?")
    arrow(ax, (77, 19.5), (70.5, 19.5))
    capsule(ax, 53, 7, 18, 4.5, "DECIDE (rounds = 2)", C["ok"])
    arrow(ax, (62, 14), (62, 11.7), "yes", fs=9, off=(2, 0), color=C["ok"])
    box(ax, 33, 14.3, 19, 10.4, "JUROR", "stalemate: bring in ONE\nextra expert for a\nfinal round", C["route"], 11, 8.4)
    arrow(ax, (53.5, 19.5), (52, 19.5), "no", fs=9, off=(0, 1.4), color=C["bad"])
    diamond(ax, 19, 19.5, 17, 11, "consensus ?")
    arrow(ax, (33, 19.5), (27.5, 19.5))
    capsule(ax, 12, 7, 17, 4.5, "DECIDE", C["ok"])
    arrow(ax, (19, 14), (19, 11.7), "yes", fs=9, off=(2, 0), color=C["ok"])
    box(ax, 1, 0.8, 28, 4.4, "Pool all final beliefs → pick the best", "", C["out"], 10)
    arrow(ax, (10.5, 19.5), (4, 5.4), "no", fs=9, off=(-2.5, 0), color=C["bad"], rad=0.25)
    capsule(ax, 33, 0.8, 33, 4.4, "margin < 0.25 → flag CONTESTED", C["bad"])
    arrow(ax, (29, 3), (33, 3))
    ax.text(69, 3.6, "A system that can say “I am not sure” is deployable.", fontsize=9.8, color=C["bad"], va="center", style="italic")
    ax.text(69, 1.6, "Every DECIDE reports: agreement · confidence · support · dissent · rounds", fontsize=8.8, color=MUTED, va="center", style="italic")
    save(fig, "fig03_moderator_flow")


# ------------------------------------------------------------------ 4. gating
def fig_gating():
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=DPI, gridspec_kw={"left": 0.06, "right": 0.98, "top": 0.82, "bottom": 0.12, "wspace": 0.22})
    fig.text(0.5, 0.93, "gate score  =  trusted competence  ÷  (1 + λ · cost in seconds)", ha="center", fontsize=19, fontweight="bold", color=C["route"])
    fig.text(0.5, 0.885, "λ = 0.3 ·  pixel agent trusted competence = 0.85 × (0.1 + 0.9 × image quality) ·  VLM competence 0.70, prior cost 600 ms ·  top-k = 2", ha="center", fontsize=11.5, color=MUTED)
    names = ["vlm_fast", "vlm_alt", "pixel", "geometry"]
    cols = [C["vlm"], C["vlm"], C["pixel"], C["geom"]]

    def score(comp, cost_s):
        return comp / (1 + 0.3 * cost_s)
    scen = [("Well-lit scene   (image quality 1.00)", [score(0.70, 0.6), score(0.70, 0.6), score(0.85, 0.005), 0.0], (2, 0)),
            ("Dark scene   (image quality 0.00)", [score(0.70, 0.6), score(0.70, 0.6), score(0.85 * 0.1, 0.005), 0.0], (0, 1))]
    for ax, (title, vals, sel) in zip(axes, scen):
        bars = ax.bar(names, vals, color=cols, width=0.62, edgecolor=[INK if i in sel else "none" for i in range(4)], linewidth=[3 if i in sel else 0 for i in range(4)])
        for b, v, i in zip(bars, vals, range(4)):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}" + ("\nSELECTED" if i in sel else ""), ha="center", va="bottom", fontsize=12, fontweight="bold" if i in sel else "normal", color=INK)
        ax.set_ylim(0, 1.15)
        ax.set_title(title, fontsize=14, fontweight="bold", color=INK, pad=10)
        ax.set_ylabel("gate score", fontsize=11)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=11)
    axes[0].text(0.5, -0.14, "cheap, competent pixel expert is picked, plus one VLM", transform=axes[0].transAxes, ha="center", fontsize=11, color=C["ok"])
    axes[1].text(0.5, -0.14, "the pixel agent LOWERS ITS OWN BID in the dark → both VLMs are picked", transform=axes[1].transAxes, ha="center", fontsize=11, color=C["bad"])
    save(fig, "fig04_gating")


# ------------------------------------------------------------------ 5. belief revision + over-confidence failure
def fig_beliefs():
    fig = plt.figure(figsize=(16, 9), dpi=DPI)
    gs = fig.add_gridspec(1, 2, left=0.06, right=0.98, top=0.86, bottom=0.12, wspace=0.18)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fig.text(0.5, 0.945, "b'ᵢ(v)  ∝  Πⱼ  bⱼ(v) ^ eᵢⱼ ,    eᵢᵢ = σ + (1−σ)·wᵢ ,    eᵢⱼ = (1−σ)·wⱼ", ha="center", fontsize=19, fontweight="bold", color=C["mod"])
    fig.text(0.5, 0.905, "log-opinion (geometric) pooling  ·  σ = stubbornness  ·  w = normalised trust  ·  Friedkin–Johnsen / DeGroot opinion dynamics", ha="center", fontsize=11.5, color=MUTED)
    pix = {"red": 0.46, "blue": 0.54}
    vlm = {"red": 0.88, "blue": 0.12}
    trust = {"pixel": 0.85, "vlm_fast": 0.70}
    pix2 = revise("pixel", {"pixel": pix, "vlm_fast": vlm}, trust, 0.5, ["red", "blue"])
    vlm2 = revise("vlm_fast", {"pixel": pix, "vlm_fast": vlm}, trust, 0.5, ["red", "blue"])
    labels = ["pixel\nbefore", "pixel\nafter", "vlm_fast\nbefore", "vlm_fast\nafter"]
    red = [pix["red"], pix2["red"], vlm["red"], vlm2["red"]]
    blue = [pix["blue"], pix2["blue"], vlm["blue"], vlm2["blue"]]
    x = range(4)
    a1.bar([i - 0.19 for i in x], red, 0.36, color="#dc2626", label="P(red)")
    a1.bar([i + 0.19 for i in x], blue, 0.36, color="#2563eb", label="P(blue)")
    for i in x:
        a1.text(i - 0.19, red[i] + 0.015, f"{red[i]:.2f}", ha="center", fontsize=11)
        a1.text(i + 0.19, blue[i] + 0.015, f"{blue[i]:.2f}", ha="center", fontsize=11)
    a1.axhline(0.5, color=MUTED, ls=":")
    a1.set_xticks(list(x), labels, fontsize=11)
    a1.set_ylim(0, 1.05)
    a1.set_title("A. Real debate (red car): pixel concedes, vlm_fast holds", fontsize=13, fontweight="bold", loc="left")
    a1.legend(frameon=False, fontsize=11, loc="upper left")
    a1.grid(axis="y", color=GRID)
    a1.set_axisbelow(True)
    a1.text(0.5, -0.17, "recomputed with mamoe.beliefs.revise, σ = 0.5, trust pixel 0.85 · vlm 0.70  (matches the logged 0.57 / 0.80 within rounding)", transform=a1.transAxes, ha="center", fontsize=9.5, color=MUTED)
    ps = [0.5 + 0.005 * i for i in range(0, 100)]
    for sigma, col in ((0.2, "#dc2626"), (0.5, "#d97706"), (0.8, "#059669")):
        ys = []
        for p in ps:
            me = {"right": 0.70, "wrong": 0.30}
            peer = {"wrong": p, "right": 1 - p}
            ys.append(revise("me", {"me": me, "peer": peer}, {"me": 1.0, "peer": 1.0}, sigma, ["right", "wrong"])["right"])
        a2.plot(ps, ys, color=col, lw=3, label=f"σ = {sigma}")
    a2.axhline(0.5, color=INK, lw=1.2, ls="--")
    a2.text(0.505, 0.51, "below this line the correct agent CONCEDES", fontsize=11, color=C["bad"], va="bottom", fontweight="bold")
    a2.set_xlabel("peer's stated confidence in the WRONG answer", fontsize=11.5)
    a2.set_ylabel("my posterior on the RIGHT answer\n(I start at 0.70, equal trust)", fontsize=11.5)
    a2.set_ylim(0, 0.85)
    a2.set_title("B. Failure mode: an over-confident wrong peer wins", fontsize=13, fontweight="bold", loc="left")
    a2.legend(frameon=False, fontsize=11.5, loc="upper right")
    a2.grid(color=GRID)
    a2.set_axisbelow(True)
    a2.text(0.5, -0.17, "confidence-driven concession is only as safe as the confidence is calibrated", transform=a2.transAxes, ha="center", fontsize=10.5, color=C["bad"])
    save(fig, "fig05_belief_revision")


# ------------------------------------------------------------------ 6. results (real data)
def _load(name):
    p = ROOT / "outputs" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fig_results():
    data = _load("eval_stress_detector.json") or _load("eval_stress.json")
    if data is None:
        print("no eval json: skipping fig06")
        return
    res = data["results"]
    fig = plt.figure(figsize=(16, 9), dpi=DPI)
    gs = fig.add_gridspec(1, 2, left=0.06, right=0.985, top=0.88, bottom=0.14, wspace=0.16, width_ratios=[1.05, 1])
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fig.text(0.5, 0.94, "EARLIER hand-made stress set (N = 42, boxes matched to the detector): mixtures looked competitive. Superseded by the real COCO result (figure 12).", ha="center", fontsize=15, fontweight="bold", color=INK)
    short = {"vlm_fast only": "vlm_fast only", "vlm_alt only": "vlm_alt only", "pixel only": "pixel only", "dense ensemble": "dense (all 3 + vote)",
             "MoE top-2 STATIC gate": "top-2 static +debate", "MoE top-2 INPUT-AWARE gate": "top-2 input-aware +debate",
             "MoE top-2 INPUT-AWARE, vote only": "top-2 input-aware, vote only", "MoE top-1 INPUT-AWARE": "top-1 input-aware", "MoE top-2 INPUT-AWARE+learn": "top-2 +debate +gate learning"}
    colr = {"vlm_fast only": C["vlm"], "vlm_alt only": C["vlm"], "pixel only": C["pixel"], "dense ensemble": C["out"]}
    for k, r in res.items():
        c = colr.get(k, C["mod"])
        a1.scatter(r["mean_charged_ms"], r["accuracy"], s=170, color=c, edgecolor="white", zorder=3)
        dx, dy, ha = 60, 0.006, "left"
        if k == "MoE top-2 INPUT-AWARE gate":
            dy = -0.018
        if k == "MoE top-2 INPUT-AWARE, vote only":
            dy = 0.012
        if k == "dense ensemble":
            dy = -0.014
        if k == "vlm_alt only":
            dy = -0.012
        a1.text(r["mean_charged_ms"] + dx, r["accuracy"] + dy, short.get(k, k), fontsize=9.5, ha=ha, color=INK)
    a1.set_xlabel("mean charged compute per object (ms)  →  cheaper is left", fontsize=11.5)
    a1.set_ylabel("accuracy (colour)", fontsize=11.5)
    a1.set_title("Cost–accuracy trade-off (each dot = one configuration)", fontsize=13, fontweight="bold", loc="left")
    a1.set_xlim(-200, 3800)
    a1.set_ylim(0.5, 1.03)
    a1.grid(color=GRID)
    a1.set_axisbelow(True)
    a1.text(0.02, 0.04, "1 item = 2.4 points · 95 % interval at 0.93 ≈ ±8 pts\n→ differences of 1–2 items are NOT significant", transform=a1.transAxes, fontsize=10.5, color=C["bad"], fontweight="bold")
    conds = ["real", "dark", "fog", "blur", "dark_h", "fog_h"]
    cfgs = ["vlm_fast only", "dense ensemble", "MoE top-2 INPUT-AWARE, vote only", "MoE top-2 INPUT-AWARE gate"]
    cc = [C["vlm"], C["out"], "#f59e0b", C["mod"]]
    w = 0.2
    for j, (k, c) in enumerate(zip(cfgs, cc)):
        vals = [res[k]["accuracy_by_kind"].get(cn, 0) for cn in conds]
        a2.bar([i + (j - 1.5) * w for i in range(len(conds))], vals, w, color=c, label=short[k])
    a2.set_xticks(range(len(conds)), ["clean", "dark", "fog", "blur", "dark\n(held-out)", "fog\n(held-out)"], fontsize=10.5)
    a2.set_ylim(0.3, 1.12)
    a2.set_ylabel("accuracy per condition (6 objects each)", fontsize=11.5)
    a2.set_title("Where each system fails", fontsize=13, fontweight="bold", loc="left")
    a2.legend(frameon=False, fontsize=9.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.27))
    a2.grid(axis="y", color=GRID)
    a2.set_axisbelow(True)
    save(fig, "fig06_results")


# ------------------------------------------------------------------ 7. diversity & calibration (real data)
def fig_diversity():
    data = _load("eval_stress_detector.json") or _load("eval_stress.json")
    if data is None:
        return
    d, res = data["diversity"], data["results"]
    fig = plt.figure(figsize=(16, 9), dpi=DPI)
    gs = fig.add_gridspec(1, 2, left=0.06, right=0.985, top=0.86, bottom=0.13, wspace=0.18)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fig.text(0.5, 0.94, "Why a mixture can help — or not:  error diversity and calibration", ha="center", fontsize=18, fontweight="bold")
    labs = ["vlm_fast\nwrong", "vlm_alt\nwrong", "pixel\nwrong", "both VLMs\nwrong", "VLM and\npixel wrong", "all three\nwrong"]
    vals = [d["vlm_fast_wrong"], d["vlm_alt_wrong"], d["pixel_wrong"], d["both_vlms_wrong"], d["vlm_and_pixel_both_wrong"], d["all_three_wrong"]]
    cols = [C["vlm"], C["vlm"], C["pixel"], C["bad"], C["bad"], C["bad"]]
    a1.bar(labs, vals, color=cols, width=0.62)
    for i, v in enumerate(vals):
        a1.text(i, v + 0.3, str(v), ha="center", fontsize=13, fontweight="bold")
    a1.set_ylabel(f"items wrong (of N = {d['n']})", fontsize=11.5)
    a1.set_title(f"A. Errors barely overlap  →  oracle (any expert right) = {d['oracle_accuracy_any_expert_right']:.2f}", fontsize=13, fontweight="bold", loc="left")
    a1.grid(axis="y", color=GRID)
    a1.set_axisbelow(True)
    a1.tick_params(axis="x", labelsize=10)
    a1.text(0.5, -0.2, "oracle = ceiling for ANY combiner;  best single expert is already close to it → little headroom", transform=a1.transAxes, ha="center", fontsize=10, color=MUTED)
    ex = ["vlm_fast only", "vlm_alt only", "pixel only"]
    r_ = [res[k]["mean_conf_when_right"] for k in ex]
    w_ = [res[k]["mean_conf_when_wrong"] for k in ex]
    x = range(3)
    a2.bar([i - 0.19 for i in x], r_, 0.36, color=C["ok"], label="confidence when RIGHT")
    a2.bar([i + 0.19 for i in x], w_, 0.36, color=C["bad"], label="confidence when WRONG")
    for i in x:
        a2.text(i - 0.19, r_[i] + 0.012, f"{r_[i]:.2f}", ha="center", fontsize=11.5)
        a2.text(i + 0.19, w_[i] + 0.012, f"{w_[i]:.2f}", ha="center", fontsize=11.5)
    a2.set_xticks(list(x), ["vlm_fast", "vlm_alt", "pixel"], fontsize=12)
    a2.set_ylim(0, 1.05)
    a2.set_title("B. Does confidence tell right from wrong?", fontsize=13, fontweight="bold", loc="left")
    a2.legend(frameon=False, fontsize=11, loc="upper right")
    a2.grid(axis="y", color=GRID)
    a2.set_axisbelow(True)
    a2.text(0.5, -0.2, "a big gap = usable for concessions; pixel's gap ≈ 0 → its confidence carries no information", transform=a2.transAxes, ha="center", fontsize=10, color=C["bad"])
    save(fig, "fig07_diversity_calibration")


# ------------------------------------------------------------------ 8. real-time pipeline
def fig_realtime():
    fig, ax = canvas()
    box(ax, 1.5, 38, 15, 11, "Camera", "fixed fps (e.g. 5)\nnever blocks", C["input"])
    group(ax, 21, 33, 20, 19, "QUEUE (size 1)", C["warn"])
    for i, (t, c) in enumerate((("frame n−1", "#fcd34d"), ("frame n", C["warn"]))):
        ax.add_patch(FancyBboxPatch((23, 36.5 + i * 6.2), 16, 5, boxstyle="round,pad=0,rounding_size=0.8", fc=c, ec="white", zorder=3))
        ax.text(31, 39 + i * 6.2, t + ("  → DROPPED" if i == 0 else ""), ha="center", va="center", fontsize=10, fontweight="bold", color=INK if i == 0 else "white", zorder=4)
    ax.text(31, 34.2, "newest frame wins", ha="center", fontsize=9.5, color=C["warn"], style="italic")
    arrow(ax, (16.5, 43.5), (21, 43.5))
    group(ax, 46, 20, 52, 32, "WORKER THREAD  (one frame at a time, under a deadline)", C["route"])
    box(ax, 48.5, 40, 14, 8, "Detector", "YOLOX-tiny\n≈ 20 ms", C["detect"], 11, 9)
    box(ax, 66, 40, 15, 8, "Temporal cache", "label · IoU ≥ 0.5 ·\nappearance · age", C["warn"], 11, 8.8)
    box(ax, 84, 40, 12.5, 8, "Result", "merge cache\n+ agents", C["out"], 11, 9)
    arrow(ax, (41, 44), (48.5, 44))
    arrow(ax, (62.5, 44), (66, 44))
    arrow(ax, (81, 44), (84, 44))
    box(ax, 66, 24, 30.5, 11, "Multi-agent mixture (only on cache MISSES)", "router → experts → debate\nskips debate / extra experts when the\nDeadline says there is no time (flag: degraded)", C["mod"], 10.5, 8.8)
    arrow(ax, (73.5, 40), (73.5, 35.2), "miss", fs=9.5, off=(3, 0), color=C["bad"])
    arrow(ax, (90, 35.2), (90, 40), "answers", fs=9.5, off=(-3.6, 0), color=C["ok"])
    ax.text(69.5, 38.5, "hit → reuse", fontsize=9.5, color=C["ok"], ha="right", fontweight="bold")
    ax.text(48.5, 31.5, "• degraded answers are NOT cached\n  → next frame retries (progressive completion)\n• TTL = 15 frames: re-verify periodically", fontsize=9.3, color=INK, va="top", linespacing=1.5)
    # latency budget bar
    ax.text(1.5, 15.5, "Where the time goes (one crop, this CPU, measured):", fontsize=12, fontweight="bold", color=INK)
    parts = [("detector ≈ 20 ms", 3, C["detect"]), ("vision encoder  0.6 – 1.1 s  (dominates)", 52, C["bad"]), ("prefill 50–110 ms", 8, C["warn"]), ("decode 6–12 ms/token", 7, C["vlm"])]
    x = 1.5
    for t, w, c in parts:
        ax.add_patch(FancyBboxPatch((x, 9), w * 1.45, 4, boxstyle="round,pad=0,rounding_size=0.5", fc=c, ec="white", zorder=3))
        ax.text(x + w * 1.45 / 2, 11, t if w > 6 else "", ha="center", va="center", fontsize=9.3, color="white", fontweight="bold", zorder=4)
        x += w * 1.45
    ax.text(1.5, 6.2, "detector 20 ms  |  prefill 50–110 ms  |  decode 6–12 ms/token  — the vision encoder is ~ 90 % of the work, so the levers are: fewer crops, a cache, a deadline.", fontsize=9.8, color=MUTED)
    ax.text(1.5, 2.6, "Honest note: replaying still images with noise is the BEST case for the cache; real video must be measured before quoting a hit-rate.", fontsize=10, color=C["bad"], style="italic")
    save(fig, "fig08_realtime")


# ------------------------------------------------------------------ 9. edge measurements
def fig_edge():
    fig = plt.figure(figsize=(16, 9), dpi=DPI)
    gs = fig.add_gridspec(1, 3, left=0.055, right=0.985, top=0.84, bottom=0.14, wspace=0.28)
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    fig.text(0.5, 0.93, "Edge measurements on one laptop CPU (i7-11850H, ONNX Runtime 1.23 CPU provider)", ha="center", fontsize=17, fontweight="bold")
    threads = [1, 2, 4, 8]
    wall = [20.5, 11.9, 8.2, 6.9]
    cpu = [20.5, 23.6, 32.0, 54.0]
    a1.plot(threads, wall, "o-", color=C["route"], lw=3, ms=9, label="wall time (s)")
    a1.plot(threads, cpu, "s-", color=C["bad"], lw=3, ms=9, label="CPU time consumed (s)")
    for t, w_, c_ in zip(threads, wall, cpu):
        a1.text(t, w_ - 3.2, f"{w_}", ha="center", color=C["route"], fontsize=10.5)
        a1.text(t, c_ + 2, f"{c_:g}", ha="center", color=C["bad"], fontsize=10.5)
    a1.set_xticks(threads, ["1", "2", "4", "8 (auto)"])
    a1.set_xlabel("ONNX Runtime threads", fontsize=11)
    a1.set_title("A. Threads: 2.9× faster for 2.7× the CPU", fontsize=12.5, fontweight="bold", loc="left")
    a1.legend(frameon=False, fontsize=10.5, loc="upper left")
    a1.set_ylim(0, 62)
    a1.grid(color=GRID)
    a1.text(0.5, -0.2, "4-object job · parallel efficiency ≈ 36 % at 8 threads\n→ on a shared device, use fewer threads", transform=a1.transAxes, ha="center", fontsize=9.8, color=MUTED)
    names = ["fp32\nall", "q4 decoder\n+ int8 embed\n(config B)", "bnb4\ndecoder"]
    dec = [41.4, 11.7, 74.7]
    b = a2.bar(names, dec, color=[C["out"], C["ok"], C["bad"]], width=0.6)
    for r, v in zip(b, dec):
        a2.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v}", ha="center", fontsize=12, fontweight="bold")
    a2.set_ylabel("decode ms / token", fontsize=11)
    a2.set_title("B. Quantisation: q4 is 3.5× faster than fp32", fontsize=12.5, fontweight="bold", loc="left")
    a2.set_ylim(0, 88)
    a2.grid(axis="y", color=GRID)
    a2.set_axisbelow(True)
    a2.text(0.5, -0.26, "'smaller' ≠ 'faster': bnb4 was 1.8× SLOWER than fp32 on CPU.\nint8 / fp16 vision encoders do not run on the CPU provider.", transform=a2.transAxes, ha="center", fontsize=9.8, color=C["bad"])
    b = a3.bar(["fp32 all", "config B"], [11.7, 2.1], color=[C["out"], C["ok"]], width=0.5)
    for r, v in zip(b, [11.7, 2.1]):
        a3.text(r.get_x() + r.get_width() / 2, v + 0.3, f"{v} s", ha="center", fontsize=12, fontweight="bold")
    a3.set_ylabel("model load time (s)", fontsize=11)
    a3.set_title("C. Cold start: 5.6× faster", fontsize=12.5, fontweight="bold", loc="left")
    a3.set_ylim(0, 14)
    a3.grid(axis="y", color=GRID)
    a3.set_axisbelow(True)
    a3.text(0.5, -0.2, "matters for edge devices that restart often", transform=a3.transAxes, ha="center", fontsize=9.8, color=MUTED)
    save(fig, "fig09_edge_measurements")


def main() -> int:
    for f in (fig_architecture, fig_sequence, fig_flow, fig_gating, fig_beliefs, fig_results, fig_diversity, fig_realtime, fig_edge):
        f()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
