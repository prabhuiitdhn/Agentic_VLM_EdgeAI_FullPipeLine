"""Ablation: is the mixture actually better than its parts, and at what cost?

Task: name the main COLOUR of an object (a fact where the experts can disagree and the answer can be checked).
Items: real crops from your input images (ground truth set by eye) + synthetic solid shapes (controlled, easy).
Configurations: each expert alone · dense ensemble (everyone answers, weighted vote) · sparse MoE (top-k + debate), with
and without online learning of the gate.

HONEST LIMITS (also printed in the output): N is tiny (it demonstrates the METHOD, it is not a benchmark), ground truth was
labelled by one person, synthetic items favour the pixel expert, and the accepted-colour sets (e.g. silver ~ gray ~ white) are a choice.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from mamoe.blackboard import Region
from mamoe.config import SystemConfig, load_config
from mamoe.factory import build_experts
from mamoe.system import MultiAgentSystem


@dataclass
class Item:
    name: str
    image: np.ndarray
    region: Region
    accepted: set[str]
    kind: str  # real | synthetic | a stress condition
    detected: bool = True           # False = the detector missed it (only possible with --detector)
    det_info: Optional[dict] = None  # {"label", "score", "iou"} of the matched detection


def apply_detector(items: list["Item"], threads: int = 0, conf: float = 0.25, iou_min: float = 0.5) -> dict:
    """End-to-end mode: replace each hand-drawn ground-truth box by the box the REAL detector (YOLOX) finds for it.

    A detection matches an item when its IoU with the ground-truth box is >= iou_min (best IoU wins). No match = the
    detector missed the object: the item is then wrong for every configuration, so detector errors are part of the score.
    Synthetic squares are not natural images and keep their given box."""
    from mamoe import adapters
    from mamoe.realtime import _iou

    detector = adapters.load_detector(threads=threads)
    per_kind: dict[str, list[bool]] = {}
    ious: list[float] = []
    for it in items:
        if it.kind == "synthetic":
            continue
        gt = it.region.bbox
        best, best_iou = None, 0.0
        for d in detector.detect(it.image, conf_threshold=conf):
            v = _iou(gt, (d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
            if v > best_iou:
                best, best_iou = d, v
        hit = best is not None and best_iou >= iou_min
        per_kind.setdefault(it.kind, []).append(hit)
        it.detected = hit
        if hit:
            ious.append(best_iou)
            it.det_info = {"label": best.label, "score": round(float(best.score), 3), "iou": round(best_iou, 3)}
            it.region = Region(1, best.label, (best.bbox.x1, best.bbox.y1, best.bbox.x2, best.bbox.y2))
    allhits = [h for v in per_kind.values() for h in v]
    return {"detector_recall": round(sum(allhits) / max(len(allhits), 1), 3), "n_real": len(allhits),
            "mean_iou_when_found": round(sum(ious) / len(ious), 3) if ious else None,
            "recall_by_condition": {k: round(sum(v) / len(v), 3) for k, v in per_kind.items()},
            "missed": [f"{i.name}" for i in items if not i.detected]}


REAL = [  # (image file, name, label, bbox, accepted colours)  -- ground truth read by eye from the crops
    ("image_2.jpg", "taxi (yellow car)", "car", (8, 100, 132, 187), {"yellow"}),
    ("image_2.jpg", "silver car", "car", (178, 98, 318, 180), {"silver", "gray", "white"}),
    ("image_2.jpg", "red car", "car", (128, 97, 182, 160), {"red"}),
    ("image_2.jpg", "pedestrian (blue top)", "person", (322, 78, 430, 288), {"blue"}),
    ("image_1.jpg", "blue truck", "truck", (665, 68, 768, 140), {"blue"}),
    ("image_1.jpg", "black SUV", "car", (622, 78, 676, 127), {"black"}),
]
SYNTHETIC = [("red", (40, 40, 220)), ("green", (60, 180, 60)), ("yellow", (50, 220, 235)), ("blue", (200, 90, 30)),
             ("purple", (160, 60, 130)), ("orange", (30, 140, 240))]  # BGR


def degrade(img: np.ndarray, kind: str) -> np.ndarray:
    """Adverse-condition variants of a real frame (same boxes, same ground truth)."""
    if kind == "dark":   # low light (the level the first analysis looked at)
        return np.clip(img.astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
    if kind == "dark_h":  # HELD-OUT milder level: not used when choosing the quality thresholds
        return np.clip(img.astype(np.float32) * 0.50, 0, 255).astype(np.uint8)
    if kind == "fog":    # veiling light: washes out colour
        return np.clip(0.45 * img.astype(np.float32) + 0.55 * 200.0, 0, 255).astype(np.uint8)
    if kind == "fog_h":  # HELD-OUT milder fog
        return np.clip(0.70 * img.astype(np.float32) + 0.30 * 200.0, 0, 255).astype(np.uint8)
    if kind == "blur":   # heavy loss of detail
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(8, w // 8), max(8, h // 8)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(kind)


def build_items(images_dir: str, stress: bool = False) -> list[Item]:
    items: list[Item] = []
    cache: dict[str, Optional[np.ndarray]] = {}
    for fname, name, label, bbox, accepted in REAL:
        if fname not in cache:
            cache[fname] = cv2.imread(str(Path(images_dir) / fname))
        img = cache[fname]
        if img is None:
            print(f"[warn] {fname} not found in {images_dir}: skipping real item '{name}'")
            continue
        region = Region(1, label, tuple(float(v) for v in bbox))
        items.append(Item(name, img, region, accepted, "real"))
        if stress:
            for cond in ("dark", "fog", "blur", "dark_h", "fog_h"):
                items.append(Item(f"{name} [{cond}]", degrade(img, cond), region, accepted, cond))
    for name, bgr in SYNTHETIC:
        img = np.full((160, 160, 3), 200, np.uint8)
        cv2.rectangle(img, (35, 35), (125, 125), bgr, -1)
        items.append(Item(f"synthetic {name} box", img, Region(1, "object", (20.0, 20.0, 140.0, 140.0)), {name}, "synthetic"))
    return items


CONFIGS: dict[str, dict] = {
    "vlm_fast only":      {"routing": {"mode": "single:vlm_fast"}, "aggregation": {"max_debate_rounds": 0}},
    "vlm_alt only":       {"routing": {"mode": "single:vlm_alt"}, "aggregation": {"max_debate_rounds": 0}},
    "pixel only":         {"routing": {"mode": "single:pixel"}, "aggregation": {"max_debate_rounds": 0}, "quality_aware": False},
    "dense ensemble":     {"routing": {"mode": "dense"}, "aggregation": {"max_debate_rounds": 0}, "quality_aware": False},
    "MoE top-2 STATIC gate":      {"routing": {"mode": "topk", "k": 2}, "reliability": {"strength": 1e9}, "quality_aware": False},
    "MoE top-2 INPUT-AWARE gate": {"routing": {"mode": "topk", "k": 2}, "reliability": {"strength": 1e9}, "quality_aware": True},
    "MoE top-2 INPUT-AWARE, vote only": {"routing": {"mode": "topk", "k": 2}, "reliability": {"strength": 1e9}, "quality_aware": True,
                                         "aggregation": {"max_debate_rounds": 0}},  # same gate, but NO debate: isolates what talking adds
    "MoE top-1 INPUT-AWARE":      {"routing": {"mode": "topk", "k": 1}, "reliability": {"strength": 1e9}, "quality_aware": True},
    "MoE top-2 INPUT-AWARE+learn": {"routing": {"mode": "topk", "k": 2}, "reliability": {"strength": 4}, "quality_aware": True},
}


def _evaluate(name: str, overrides: dict, base: SystemConfig, experts, items: list[Item]) -> dict:
    overrides = dict(overrides)
    quality_aware = overrides.pop("quality_aware", True)
    for e in experts:
        if hasattr(e, "quality_aware"):
            e.quality_aware = quality_aware
    cfg = load_config(None, {**json.loads(base.model_dump_json()), **{k: {**json.loads(base.model_dump_json())[k], **v} for k, v in overrides.items()}})
    for e in experts:
        e._cost_history.clear()
    system = MultiAgentSystem(experts, cfg)
    rows = []
    reports = []
    for it in items:
        if not it.detected:  # the detector never produced this object: nothing for the agents to look at
            rows.append({"item": it.name, "kind": it.kind, "predicted": "(missed by detector)", "accepted": sorted(it.accepted),
                         "correct": False, "confidence": 0.0, "rounds": 0, "contested": False, "charged_ms": 0.0, "experts_consulted": 0})
            continue
        rep = system.run(it.image, [it.region], ["color"], with_caption=False)
        reports.append(rep)
        a = rep.regions[0].attributes["color"]
        consulted = sum(1 for s in rep.metrics["expert_stats"].values() if s["real_calls"] + s["memo_hits"] > 0)
        rows.append({"item": it.name, "kind": it.kind, "predicted": a["value"], "accepted": sorted(it.accepted),
                     "correct": a["value"] in it.accepted, "confidence": a["confidence"], "rounds": a["debate_rounds"],
                     "contested": a["contested"], "charged_ms": rep.metrics["charged_ms_total"], "experts_consulted": consulted})
    n = len(rows)
    right = [r for r in rows if r["correct"]]
    wrong = [r for r in rows if not r["correct"]]
    answered_wrong = [r for r in wrong if r["predicted"] != "(missed by detector)"]  # confidence stats only for items the agents saw
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    return {
        "config": name, "n": n, "accuracy": round(len(right) / n, 3),
        "accuracy_by_kind": {k: mean([r["correct"] for r in rows if r["kind"] == k]) for k in dict.fromkeys(r["kind"] for r in rows)},
        "mean_charged_ms": round(sum(r["charged_ms"] for r in rows) / n, 1),
        "mean_experts_consulted": mean([r["experts_consulted"] for r in rows]),
        "debate_rate": mean([r["rounds"] > 0 for r in rows]), "contested_rate": mean([r["contested"] for r in rows]),
        "mean_conf_when_right": mean([r["confidence"] for r in right]), "mean_conf_when_wrong": mean([r["confidence"] for r in answered_wrong]),
        "wrong_items": [f"{r['item']} -> {r['predicted']}" for r in wrong], "rows": rows,
        "gate_reliability": system.reliability.snapshot(), "_reports": reports, "_routing": cfg.routing.model_dump(),
    }


def _diversity(results: dict[str, dict]) -> dict:
    """Error overlap between single experts: independent errors are what make a mixture worthwhile."""
    def wrong(cfg):
        return {r["item"] for r in results[cfg]["rows"] if not r["correct"]}
    fast, precise, pixel = wrong("vlm_fast only"), wrong("vlm_alt only"), wrong("pixel only")
    n = results["pixel only"]["n"]
    return {"n": n, "vlm_fast_wrong": len(fast), "vlm_alt_wrong": len(precise), "pixel_wrong": len(pixel),
            "both_vlms_wrong": len(fast & precise), "vlm_and_pixel_both_wrong": len((fast | precise) & pixel),
            "all_three_wrong": len(fast & precise & pixel), "oracle_accuracy_any_expert_right": round(1 - len(fast & precise & pixel) / n, 3)}


def markdown(results: dict[str, dict], div: dict, wall: float) -> str:
    kinds = list(next(iter(results.values()))["accuracy_by_kind"])
    L = ["| configuration | acc (all) | " + " | ".join(f"acc {k}" for k in kinds) + " | mean cost ms | experts/item | debate | contested | conf right | conf wrong |",
         "|---|---|" + "---|" * len(kinds) + "---|---|---|---|---|---|"]
    for r in results.values():
        L.append(f"| {r['config']} | {r['accuracy']:.2f} | " + " | ".join(str(r["accuracy_by_kind"][k]) for k in kinds)
                 + f" | {r['mean_charged_ms']:.0f} | {r['mean_experts_consulted']} | {r['debate_rate']} | {r['contested_rate']} | "
                 f"{r['mean_conf_when_right']} | {r['mean_conf_when_wrong']} |")
    L += ["", "Errors per configuration:"] + [f"- **{r['config']}**: {', '.join(r['wrong_items']) or 'none'}" for r in results.values()]
    L += ["", f"Error overlap (N={div['n']}): {json.dumps(div)}", f"\n_Evaluation wall time {wall:.0f} s._"]
    return "\n".join(L)


def build_coco_items(cfg_dataset) -> list[Item]:
    """Real open-source images (COCO val2017) with the caption-derived silver-standard colour. No synthetic items."""
    from mamoe import realdata

    items = []
    for it in realdata.load_sample(cfg_dataset):
        x, y, w, h = it["bbox"]
        items.append(Item(f"{it['category']} #{it['ann_id']}", it["image"], Region(1, it["category"], (float(x), float(y), float(x + w), float(y + h))),
                          realdata.accepted_colors(it["color"]), "coco"))
    return items


def run_evaluation(config_path: str, out_dir: Path, images_dir: str, stress: bool = False, threads: int = 0, detector: bool = False,
                   dataset: bool = False) -> int:
    import time

    base = load_config(config_path, {"intra_op_threads": threads} if threads else None)
    items = build_coco_items(base.dataset) if dataset else build_items(images_dir, stress)
    det_stats = None
    if detector:
        det_stats = apply_detector(items, threads)
        print("END-TO-END mode: boxes come from the real YOLOX detector, not from hand-drawn ground truth.")
        print("detector:", json.dumps(det_stats))
    print(f"{len(items)} items: " + ", ".join(f"{k}={sum(i.kind == k for i in items)}" for k in dict.fromkeys(i.kind for i in items)) + ". Loading experts ...")
    experts = build_experts(base)
    from mamoe.experts.classical import image_quality

    print("image quality score per condition (1 = trusted for colour; thresholds fixed a priori, see classical.image_quality):")
    for kind in dict.fromkeys(i.kind for i in items):
        qs = [image_quality(i.image)["quality"] for i in items if i.kind == kind and i.kind != "synthetic"]
        if qs:
            print(f"   {kind:9} mean quality {sum(qs) / len(qs):.2f}  (min {min(qs):.2f}, max {max(qs):.2f})")
    start = time.perf_counter()
    results = {}
    for name, ov in CONFIGS.items():
        results[name] = _evaluate(name, ov, base, experts, items)
        print(f"  done: {name:20} acc={results[name]['accuracy']:.2f}  cost={results[name]['mean_charged_ms']:.0f} ms")
    div = _diversity(results)
    wall = time.perf_counter() - start
    out_dir.mkdir(parents=True, exist_ok=True)
    from mamoe.usage_log import write_logs

    tag = ("coco" if dataset else ("stress" if stress else "clean")) + ("_detector" if detector else "")
    for name, r in results.items():  # one usage log per configuration: how much of the mixture each setup really uses
        slug = name.lower().replace(" ", "_").replace("-", "")
        write_logs(r.pop("_reports"), out_dir, f"eval_{tag}_{slug}", {"mode": r["_routing"]["mode"], "k": r["_routing"]["k"],
                                                                   "regions": r["n"], "config": name})
    base_name = ("eval_coco" if dataset else ("eval_stress" if stress else "eval_results")) + ("_detector" if detector else "")
    (out_dir / f"{base_name}.json").write_text(json.dumps({"detector": det_stats, "diversity": div, "results": results}, indent=2), encoding="utf-8")
    md = markdown(results, div, wall)
    if det_stats:
        md = (f"**End-to-end: boxes from the real YOLOX detector.** Detector recall {det_stats['detector_recall']} on {det_stats['n_real']} real items "
              f"(mean IoU {det_stats['mean_iou_when_found']}); by condition {json.dumps(det_stats['recall_by_condition'])}; "
              f"missed: {', '.join(det_stats['missed']) or 'none'}. A miss counts as wrong in every configuration.\n\n" + md)
    (out_dir / f"{base_name}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print("\nLIMITS: " + ("small real sample (COCO val2017), colour labels derived from human captions (silver standard, some noise); inference check, not a benchmark."
                         if dataset else "tiny N, one labeller, synthetic items favour the pixel expert. Demonstrates the method; it is not a benchmark."))
    return 0
