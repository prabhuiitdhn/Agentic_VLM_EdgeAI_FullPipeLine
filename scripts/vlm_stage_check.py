"""DEV CHECK (not part of the product): run the real agent + real VLM on real photos using HAND-PLACED boxes.

Why: there are no detector weights on this machine yet. This script stands in for the detector ONLY, with boxes
read by eye from the two sample images, so the rest of the pipeline (agent, crops, SmolVLM on ONNX Runtime,
prompts, report) can be tested on real photos. Once models/detector/yolov8n.onnx exists, use the real command:

    python -m edgevlm run --image <photo> --prompt "Find the people and describe their color and position"

Usage:  python scripts/vlm_stage_check.py [--images-dir D:\\innovation\\Staff_VLM\\inference_c++\\input_images]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import cv2  # noqa: E402

from doubles import MockDetector  # noqa: E402  (test double: scripted detections)
from edgevlm.core.config import load_config  # noqa: E402
from edgevlm.core.types import BBox, Detection  # noqa: E402
from edgevlm.detection.coco import COCO80  # noqa: E402
from edgevlm.pipeline.factory import build_app  # noqa: E402
from edgevlm.pipeline.report import format_trace, save_report  # noqa: E402


def box(label: str, score: float, xyxy: tuple[int, int, int, int]) -> Detection:
    return Detection(BBox(*xyxy), label, COCO80.index(label), score)


# boxes in the pixel space of the original images (image_1: 768x384, image_2: 540x360)
SCENES = {
    "image_1.jpg": ("Find the people and describe their color and position", [
        box("person", .90, (205, 60, 330, 358)), box("person", .85, (113, 98, 183, 270)),
        box("person", .84, (385, 72, 445, 262)), box("person", .70, (463, 92, 503, 205)),
        box("truck", .88, (665, 68, 768, 140)), box("car", .80, (622, 78, 676, 127))]),
    "image_2.jpg": ("Find the cars and describe their color and position", [
        box("person", .93, (322, 78, 430, 288)), box("car", .92, (8, 100, 132, 187)),
        box("car", .90, (178, 98, 318, 180)), box("car", .85, (128, 97, 182, 160)),
        box("handbag", .70, (400, 170, 428, 222))]),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images-dir", type=Path, default=Path(r"D:\innovation\Staff_VLM\inference_c++\input_images"))
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config, {"agent": {"top_k": 4, "max_vlm_calls": 6}})
    out_dir = config.resolve(config.output_dir)
    for name, (prompt, detections) in SCENES.items():
        image = cv2.imread(str(args.images_dir / name))
        if image is None:
            print(f"[SKIP] cannot read {args.images_dir / name}")
            continue
        with build_app(config, detector=MockDetector(COCO80, detections)) as app:
            report = app.agent.run(prompt, image)
            print("=" * 80 + f"\n{name}  PROMPT: {prompt}\n")
            print(format_trace(report) + "\n\n" + report.final_summary + f"\n\nmetrics: {report.metrics}")
            print(app.profiler.format_table())
            save_report(report, image, out_dir, "real_" + Path(name).stem)
    print(f"\nSaved annotated images + JSON in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
