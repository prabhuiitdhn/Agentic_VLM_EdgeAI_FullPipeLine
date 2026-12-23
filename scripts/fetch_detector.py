"""Fetch an open-source object detector (ONNX) into models/detector/ and verify it loads.

    python scripts/fetch_detector.py                 # yolox_tiny (19 MB, 416x416, COCO mAP 32.8)
    python scripts/fetch_detector.py --name yolox_s  # 34 MB, 640x640, COCO mAP 40.5
    python scripts/fetch_detector.py --list

Why YOLOX: Apache-2.0 licence (YOLOv5/v8/v11 from Ultralytics are AGPL-3.0, which matters if you ship a product) and the authors
publish ready-made ONNX files on GitHub releases, so no PyTorch export step is needed. Source:
https://github.com/Megvii-BaseDetection/YOLOX  (release 0.1.1rc0). Only the model file is downloaded; nothing else is installed.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
MODELS = {  # name: (input size, COCO val mAP reported by the authors, note)
    "yolox_nano": (416, 25.8, "3.5 MB - smallest, weakest"),
    "yolox_tiny": (416, 32.8, "19 MB - good default for a tiny CPU"),
    "yolox_s": (640, 40.5, "34 MB - better accuracy, ~2.4x the pixels of tiny"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="yolox_tiny", choices=sorted(MODELS))
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "detector")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.list:
        for n, (size, mAP, note) in MODELS.items():
            print(f"{n:11} input {size}x{size}  mAP {mAP}  {note}")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"{args.name}.onnx"
    if dest.exists() and not args.force:
        print(f"[skip] {dest} already exists (use --force to re-download)")
    else:
        url = f"{BASE}{args.name}.onnx"
        print(f"downloading {url}")
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as f:
            total = int(resp.headers.get("Content-Length", 0))
            got = 0
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
            if total and got != total:
                tmp.unlink()
                sys.exit(f"[FAIL] incomplete download: {got} of {total} bytes")
        tmp.replace(dest)

    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    import onnxruntime as ort

    sess = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
    i, o = sess.get_inputs()[0], sess.get_outputs()[0]
    print(f"[OK] {dest}  {dest.stat().st_size / 1e6:.1f} MB\n     sha256 {digest}\n     input  {i.name} {i.shape} {i.type}\n     output {o.name} {o.shape} {o.type}")
    print("     licence: Apache-2.0 (YOLOX). Output is RAW (grid offsets not applied): use detector.output_format: yolox")
    return 0


if __name__ == "__main__":
    sys.exit(main())
