"""Quantise the detector ONNX model to INT8 with ONNX Runtime's own tooling.

  python scripts/quantize_detector.py --model models/detector/yolov8n.onnx \
         --calib-dir path/to/~100_representative_images --out models/detector/yolov8n_int8.onnx

static  (default): QDQ format, needs calibration images; best accuracy/latency for conv nets.
dynamic          : weights only, no data needed; often NOT faster for convolutions on CPU - measure.

ALWAYS compare accuracy and latency before/after (python -m edgevlm benchmark ...); quantisation
is a trade-off, not a free win.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static  # noqa: E402

from edgevlm.detection.preprocess import letterbox, to_nchw  # noqa: E402


class ImageCalibrationReader(CalibrationDataReader):
    """Feeds real, letterboxed images so activation ranges match deployment preprocessing."""

    def __init__(self, folder: Path, input_name: str, size: int, limit: int, mode: str = "bgr255") -> None:
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})[:limit]
        if not files:
            raise SystemExit(f"No images found in {folder}")
        self._iter = iter(files)
        self._input_name, self._size, self._mode = input_name, size, mode

    def get_next(self):
        path = next(self._iter, None)
        if path is None:
            return None
        image = cv2.imread(str(path))
        if image is None:
            return self.get_next()
        boxed, _ = letterbox(image, self._size)
        return {self._input_name: to_nchw(boxed, self._mode)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=["static", "dynamic"], default="static")
    parser.add_argument("--calib-dir", type=Path)
    parser.add_argument("--size", type=int, default=416, help="model input size (YOLOX-tiny 416, YOLOX-s 640)")
    parser.add_argument("--preprocess", choices=["rgb01", "bgr255"], default="bgr255", help="must match the model (YOLOX = bgr255)")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    if args.mode == "dynamic":
        quantize_dynamic(str(args.model), str(args.out), weight_type=QuantType.QUInt8)
    else:
        if not args.calib_dir:
            parser.error("--calib-dir is required for static quantisation")
        import onnxruntime as ort

        input_name = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"]).get_inputs()[0].name
        quantize_static(
            str(args.model), str(args.out),
            ImageCalibrationReader(args.calib_dir, input_name, args.size, args.limit, args.preprocess),
            quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        )
    print(f"Wrote {args.out}  ({args.model.stat().st_size / 1e6:.1f} MB -> {args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
