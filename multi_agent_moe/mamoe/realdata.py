"""Real open-source evaluation data: COCO val2017 images + object boxes. NOTHING here is synthetic and huggingface.co is never contacted.

Colour labels come from the HUMAN-WRITTEN COCO captions (5 per image) and are a SILVER standard, not per-object hand annotation:
an object is labelled only when
  * it is the only non-crowd instance of its class in the image (so the caption's noun refers to it),
  * at least `min_caption_votes` captions name the SAME single colour directly before that noun ("a red double decker bus"),
  * no caption names a different colour for that noun and none names two colours ("red and white bus": mixed objects are dropped).
Expect some label noise (a caption may describe another vehicle, or a colour as seen in shade): audit the contact sheet before trusting numbers.

Big files (annotation zip, images) live in the cache dir (env MAMOE_DATA_CACHE, default ~/mamoe_data_cache), outside the repository. Only the
small labelled sample.json is committed. COCO annotations are CC BY 4.0; the images are Flickr images with their own licences: do not redistribute them.
"""
from __future__ import annotations

import json
import os
import random
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from mamoe.config import ROOT, DatasetConfig

COLORS = ("black", "white", "red", "blue", "green", "yellow", "gray", "grey", "brown", "orange", "silver", "pink", "purple")
NOUNS = {
    "car": ("car", "cars", "suv", "taxi", "sedan", "van"),
    "bus": ("bus", "buses"),
    "truck": ("truck", "trucks", "pickup"),
    "motorcycle": ("motorcycle", "motorbike", "scooter"),
    "bicycle": ("bicycle", "bike"),
    "boat": ("boat", "ship", "sailboat", "canoe", "kayak", "yacht"),
    "airplane": ("airplane", "plane", "jet", "aircraft", "airliner"),
    "train": ("train", "locomotive"),
}
EQUIVALENT = {"gray": {"gray", "silver"}, "silver": {"gray", "silver"}}   # a "silver" car is often called gray: both accepted


def accepted_colors(color: str) -> set[str]:
    return set(EQUIVALENT.get(color, {color}))


def check_source(cfg: DatasetConfig) -> None:
    if cfg.source == "huggingface" and not cfg.allow_huggingface:
        raise RuntimeError("dataset.source is 'huggingface' but dataset.allow_huggingface is false: huggingface.co is not used by default. "
                           "Use source: coco_captions or local_folder.")
    if cfg.source == "huggingface":
        raise NotImplementedError("a Hugging Face loader is intentionally not implemented: keep using coco_captions / local_folder")


def cache_dir(cfg: DatasetConfig) -> Path:
    p = Path(cfg.cache_dir or os.environ.get("MAMOE_DATA_CACHE") or Path.home() / "mamoe_data_cache")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _download(url: str, dest: Path, timeout: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def ensure_annotations(cfg: DatasetConfig) -> tuple[Path, Path]:
    """instances_val2017.json + captions_val2017.json from the COCO annotation zip (downloaded once into the cache)."""
    c = cache_dir(cfg)
    inst, caps = c / "annotations" / "instances_val2017.json", c / "annotations" / "captions_val2017.json"
    if not (inst.exists() and caps.exists()):
        zp = c / "annotations_trainval2017.zip"
        if not zp.exists():
            print(f"downloading {cfg.coco_annotations_url} (253 MB, once) ...")
            _download(cfg.coco_annotations_url, zp, timeout=120)
        with zipfile.ZipFile(zp) as z:
            for n in ("annotations/instances_val2017.json", "annotations/captions_val2017.json"):
                z.extract(n, c)
    return inst, caps


def caption_colors(caption: str, nouns: tuple[str, ...]) -> set[str]:
    """Colours named in front of one of the nouns (up to two words in between: 'red double decker bus'). Every colour word inside the
    matched span counts, so 'red and white bus' yields {red, white} (a mixed object: the caller drops it)."""
    pat = re.compile(r"\b(?:" + "|".join(COLORS) + r")\b\s+(?:[a-z\-]+\s+){0,2}?(?:" + "|".join(nouns) + r")\b", re.I)
    word = re.compile(r"\b(" + "|".join(COLORS) + r")\b")
    found = set()
    for m in pat.finditer(caption.lower()):
        for w in word.findall(m.group(0)):
            found.add("gray" if w == "grey" else w)
    return found


def candidates(cfg: DatasetConfig) -> list[dict]:
    inst_p, caps_p = ensure_annotations(cfg)
    inst = json.loads(inst_p.read_text(encoding="utf-8"))
    caps = defaultdict(list)
    for a in json.loads(caps_p.read_text(encoding="utf-8"))["annotations"]:
        caps[a["image_id"]].append(a["caption"])
    cat_name = {c["id"]: c["name"] for c in inst["categories"]}
    files = {i["id"]: i["file_name"] for i in inst["images"]}
    per_image: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for a in inst["annotations"]:
        name = cat_name[a["category_id"]]
        if name in cfg.categories and not a["iscrowd"]:
            per_image[(a["image_id"], name)].append(a)
    out = []
    for (img_id, name), anns in per_image.items():
        if len(anns) != 1:
            continue                                      # the caption's noun must refer to this one object
        a = anns[0]
        x, y, w, h = a["bbox"]
        if min(w, h) < cfg.min_box_px:
            continue
        votes, mixed = Counter(), False
        for cap in caps[img_id]:
            found = caption_colors(cap, NOUNS[name])
            if len(found) >= 2:
                mixed = True
            elif found:
                votes[next(iter(found))] += 1
        if mixed or not votes:
            continue
        color, n = votes.most_common(1)[0]
        if n < cfg.min_caption_votes or len(votes) > 1:
            continue
        out.append({"ann_id": a["id"], "image_id": img_id, "file_name": files[img_id], "category": name, "bbox": [x, y, w, h],
                    "color": color, "votes": n, "captions": caps[img_id][:5]})
    return out


def build_sample(cfg: DatasetConfig) -> dict:
    """Stratified sample (round-robin over category x colour buckets, seeded) -> sample.json; images are downloaded into the cache."""
    check_source(cfg)
    cand = candidates(cfg)
    rng = random.Random(cfg.seed)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in cand:
        buckets[(c["category"], c["color"])].append(c)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets)
    picked: list[dict] = []
    while len(picked) < cfg.n_samples and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(picked) < cfg.n_samples:
                picked.append(buckets[k].pop())
    for it in picked:
        fetch_image(cfg, it["file_name"])
    sample = {"source": "COCO val2017 (images, boxes, captions); colour = human-caption silver standard", "label_rule": __doc__.split("an object is labelled only when")[1].split("Expect")[0].strip(),
              "n_candidates": len(cand), "n": len(picked), "seed": cfg.seed,
              "by_color": dict(Counter(i["color"] for i in picked)), "by_category": dict(Counter(i["category"] for i in picked)), "items": picked}
    p = sample_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sample, indent=1), encoding="utf-8")
    return sample


def sample_path(cfg: DatasetConfig) -> Path:
    p = Path(cfg.sample_file)
    return p if p.is_absolute() else ROOT / p


def fetch_image(cfg: DatasetConfig, file_name: str) -> Path:
    dest = cache_dir(cfg) / "images" / file_name
    if not dest.exists():
        _download(cfg.coco_image_url.format(file_name=file_name), dest, timeout=30)
    return dest


def load_sample(cfg: DatasetConfig) -> list[dict]:
    """Items with the decoded image (BGR) ready for the evaluation harness."""
    check_source(cfg)
    p = sample_path(cfg)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run  python -m mamoe dataset build")
    items = json.loads(p.read_text(encoding="utf-8"))["items"]
    out = []
    for it in items:
        img = cv2.imread(str(fetch_image(cfg, it["file_name"])))
        if img is not None:
            out.append({**it, "image": img})
    return out


def audit_sheet(items: list[dict], path: Path, n: int = 30, cols: int = 6) -> Path:
    """Contact sheet of crops with their silver-standard colour label: LOOK at it before trusting any accuracy number."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n, len(items))
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.9 * rows), dpi=110)
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, it in zip(np.atleast_1d(axes).ravel(), items[:n]):
        x, y, w, h = (int(v) for v in it["bbox"])
        ax.imshow(cv2.cvtColor(it["image"][y:y + h, x:x + w], cv2.COLOR_BGR2RGB))
        ax.set_title(f"{it['category']}: {it['color']}", fontsize=10, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
