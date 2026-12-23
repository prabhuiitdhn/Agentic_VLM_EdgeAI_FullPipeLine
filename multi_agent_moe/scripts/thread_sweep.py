"""Resource experiment: how many ONNX Runtime threads does the mixture need?  (CPU time vs wall time)

    python scripts/thread_sweep.py [--image ...]

For each thread count it builds the experts, warms them, then runs the SAME 4-region job and records wall time, process CPU
time (all threads) and 'cores busy' = cpu / wall. On a tiny device CPU time is the budget you actually pay for (power, thermals,
other processes), so wall time alone is the wrong metric.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from mamoe.cli import load_regions  # noqa: E402
from mamoe.config import ROOT, load_config  # noqa: E402
from mamoe.factory import build_experts  # noqa: E402
from mamoe.system import MultiAgentSystem  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=r"D:\innovation\Staff_VLM\inference_c++\input_images\image_2.jpg")
    ap.add_argument("--boxes", default=str(ROOT / "examples" / "image_2_boxes.json"))
    ap.add_argument("--threads", default="0,1,2,4,8")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    image = cv2.imread(args.image)
    regions = load_regions(args.boxes, image)
    rows = []
    for t in (int(x) for x in args.threads.split(",")):
        cfg = load_config("configs/default.yaml", {"intra_op_threads": t})
        system = MultiAgentSystem(build_experts(cfg), cfg)
        system.run(image, regions[:1], ["color"])  # warm-up (lazy init, first-call costs)
        for e in system.experts:
            e._memo.clear() if hasattr(e, "_memo") else None
        walls, cpus = [], []
        for _ in range(args.repeats):
            for e in system.experts:
                e._memo.clear() if hasattr(e, "_memo") else None
            rep = system.run(image, regions, ["color", "position", "size"])
            walls.append(rep.metrics["wall_ms"])
            cpus.append(rep.metrics["cpu_ms"])
        wall, cpu = sum(walls) / len(walls), sum(cpus) / len(cpus)
        rows.append({"intra_op_threads": t or "auto", "wall_ms": round(wall), "cpu_ms": round(cpu), "cores_busy": round(cpu / wall, 2)})
        print(rows[-1], flush=True)
    print("\n| threads | wall ms | CPU ms | cores busy |\n|---|---|---|---|")
    for r in rows:
        print(f"| {r['intra_op_threads']} | {r['wall_ms']} | {r['cpu_ms']} | {r['cores_busy']} |")
    out = ROOT / "outputs" / "logs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "thread_sweep.json").write_text(json.dumps({"image": args.image, "rows": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
