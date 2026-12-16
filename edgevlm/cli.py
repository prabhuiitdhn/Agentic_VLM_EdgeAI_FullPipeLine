"""Command line interface:  python -m edgevlm <command> [options]

  doctor     check Python packages + model files; with --probe also load the models and time one run
  describe   run ONLY the VLM on an image/crop (quickest way to check your SmolVLM files work)
  run        run the full agent (detector + VLM) on ONE image
  video      run on a video / folder of frames and report how many VLM calls the memory saved
  benchmark  measure per-stage latency (detector, VLM, agent)
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2

from edgevlm import __version__
from edgevlm.core.config import AppConfig, load_config
from edgevlm.core.errors import EdgeVlmError

DEFAULT_CONFIG = "configs/default.yaml"


def _load(args: argparse.Namespace, default: str = DEFAULT_CONFIG) -> AppConfig:
    overrides: dict[str, Any] = {}
    if getattr(args, "detector", None):
        overrides.setdefault("detector", {})["backend"] = args.detector
    if getattr(args, "variant", None) is not None:  # one switch for all three VLM parts
        overrides.setdefault("vlm", {}).update(
            variant=args.variant, vision_variant=None, embed_variant=None, decoder_variant=None)
    if getattr(args, "llm_planner", False):
        overrides.setdefault("agent", {})["planner"] = "llm"
    if getattr(args, "no_cache", False):
        overrides.setdefault("cache", {})["enabled"] = False
    return load_config(getattr(args, "config", None) or default, overrides)


# ---------------------------------------------------------------------------------------- commands
def cmd_describe(args: argparse.Namespace) -> int:
    """VLM only: no detector needed."""
    from edgevlm.core.registry import VLMS
    from edgevlm.pipeline import factory  # noqa: F401  (registers backends)
    from edgevlm.runtime.profiler import Profiler

    config = _load(args)
    image = cv2.imread(args.image)
    if image is None:
        print(f"[FAIL] cannot read image: {args.image}")
        return 2
    if args.crop:
        x1, y1, x2, y2 = (int(v) for v in args.crop.split(","))
        image = image[y1:y2, x1:x2]
    profiler = Profiler()
    t = time.perf_counter()
    vlm = VLMS.create(config.vlm.backend, config=config, profiler=profiler)
    print(f"VLM loaded in {time.perf_counter() - t:.2f}s (variant='{config.vlm.variant}')")
    t = time.perf_counter()
    answer = vlm.describe(image, args.prompt, args.max_new_tokens or config.vlm.max_new_tokens)
    total_ms = (time.perf_counter() - t) * 1000
    print(f"\nPROMPT : {args.prompt}\nANSWER : {answer}\n")
    tokens = profiler.counter("vlm.generated_tokens")
    print(f"total {total_ms:.0f} ms for {tokens} generated token(s)\n")
    print(profiler.format_table())
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from edgevlm.pipeline.factory import build_app
    from edgevlm.pipeline.report import format_trace, save_report

    config = _load(args)
    image = cv2.imread(args.image)
    if image is None:
        print(f"[FAIL] cannot read image: {args.image}")
        return 2
    with build_app(config, use_llm_goal_parser=args.llm_goal) as app:
        report = app.agent.run(args.prompt, image)
        print(f"Parsed task: targets={report.task.targets} unresolved={report.task.unresolved} aspects={report.task.aspects}")
        print(format_trace(report))
        print("\nFINAL SUMMARY\n" + report.final_summary + f"\n\nmetrics: {report.metrics}\n")
        print(app.profiler.format_table())
        out_dir = config.resolve(args.out or config.output_dir)
        json_path, image_path = save_report(report, image, out_dir, Path(args.image).stem)
        print(f"\nSaved: {json_path}\n       {image_path}")
    return 0


def cmd_video(args: argparse.Namespace) -> int:
    from edgevlm.pipeline.factory import build_app
    from edgevlm.pipeline.video import iter_frames, run_video

    config = _load(args)
    with build_app(config) as app:
        frames = iter_frames(Path(args.source), args.every, args.max_frames)
        result = run_video(app.agent, args.prompt, frames)
        for r in result.reports:
            print(f"frame {r.frame_id:>5}: {r.metrics['vlm_calls']} VLM call(s), "
                  f"{r.metrics['cache_hits']} cache hit(s), {len(r.descriptions)} described")
        print(f"\nframes={result.frames} vlm_calls={result.vlm_calls} cache_hits={result.cache_hits} "
              f"naive_calls={result.naive_vlm_calls} saved={result.saved_pct:.1f}%")
        print(app.profiler.format_table())
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from edgevlm.pipeline.factory import build_app

    args.no_cache = True  # measure real VLM latency, not cache hits
    config = _load(args)
    image_path = args.image
    image = cv2.imread(image_path)
    if image is None:
        print(f"[FAIL] cannot read image: {image_path}")
        return 2
    with build_app(config) as app:
        app.detector.warmup()
        for _ in range(args.warmup):
            app.agent.run(args.prompt, image)
        app.profiler.reset()
        wall = []
        for _ in range(args.iters):
            t = time.perf_counter()
            app.agent.run(args.prompt, image)
            wall.append((time.perf_counter() - t) * 1000.0)
        print(app.profiler.format_table())
        summary = {
            "environment": {
                "python": platform.python_version(), "platform": platform.platform(),
                "processor": platform.processor(), "cpu_count": __import__("os").cpu_count(),
                "onnxruntime": importlib.import_module("onnxruntime").__version__,
                "runtime_config": config.runtime.model_dump(),
            },
            "config": {"detector": config.detector.model_dump(), "vlm": config.vlm.model_dump()},
            "prompt": args.prompt, "iters": args.iters,
            "end_to_end_ms": {"mean": round(sum(wall) / len(wall), 2), "min": round(min(wall), 2), "max": round(max(wall), 2)},
            "profile": app.profiler.summary(),
        }
    out_dir = config.resolve(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nend-to-end mean {summary['end_to_end_ms']['mean']} ms over {args.iters} runs\nSaved: {path}")
    return 0


def _check(ok: bool, name: str, fix: str = "", warn: bool = False) -> bool:
    tag = "OK  " if ok else ("WARN" if warn else "FAIL")
    print(f"[{tag}] {name}" + ("" if ok or not fix else f"\n       fix: {fix}"))
    return ok or warn


def cmd_doctor(args: argparse.Namespace) -> int:
    config = _load(args)
    good = True
    print(f"EdgeVLM {__version__} | python {platform.python_version()} | {platform.platform()}\n")
    for module, hint in [("numpy", "pip install numpy"), ("cv2", "pip install opencv-python"),
                         ("onnxruntime", "pip install onnxruntime"), ("onnx", "pip install onnx"),
                         ("pydantic", "pip install pydantic"), ("yaml", "pip install pyyaml"),
                         ("PIL", "pip install pillow")]:
        try:
            mod = importlib.import_module(module)
            _check(True, f"import {module} {getattr(mod, '__version__', '')}")
        except ImportError:
            good &= _check(False, f"import {module}", hint)
    if config.vlm.backend == "smolvlm_onnx":
        try:
            import transformers
            _check(True, f"import transformers {transformers.__version__}")
        except ImportError:
            good &= _check(False, "import transformers", "pip install transformers (needed for the VLM processor/tokenizer)")
    import onnxruntime as ort
    print(f"       ORT providers: {ort.get_available_providers()}")

    if config.detector.backend in ("yolo_onnx", "cpp_cli"):
        model = config.resolve(config.detector.model_path)
        good &= _check(model.exists(), f"detector model: {model}",
                       "put your YOLO .onnx there (e.g. an exported yolov8n.onnx) or edit detector.model_path in the config")
        if config.detector.labels_path:
            lp = config.resolve(config.detector.labels_path)
            good &= _check(lp.exists(), f"detector labels: {lp}", "one class name per line")
    if config.detector.backend == "cpp_cli":
        exe = config.resolve(config.detector.cpp_executable or "cpp/build/edgevlm_detect")
        good &= _check(exe.exists(), f"C++ binary: {exe}", "build it: see cpp/README.md")

    if config.vlm.backend == "smolvlm_onnx":
        root = config.resolve(config.vlm.model_dir)
        good &= _check(root.exists(), f"VLM directory: {root}", "set vlm.model_dir in your config")
        needed = ["config.json", "preprocessor_config.json", "tokenizer.json"]
        vcfg = config.vlm
        for stem, override in (("vision_encoder", vcfg.vision_variant), ("embed_tokens", vcfg.embed_variant),
                               ("decoder_model_merged", vcfg.decoder_variant)):
            needed.append(f"onnx/{stem}{vcfg.variant if override is None else override}.onnx")
        for rel in needed:
            good &= _check((root / rel).exists(), f"  {rel}",
                           "copy this file into the VLM directory (check vlm.variant suffix too)")
    print()
    if args.probe:
        # probe each model independently so a missing detector never hides a working VLM
        from edgevlm.core.registry import DETECTORS, VLMS
        from edgevlm.pipeline import factory  # noqa: F401  (registers backends)

        def probe(label: str, build, warm) -> None:
            nonlocal good
            try:
                t = time.perf_counter()
                obj = build()
                load_s = time.perf_counter() - t
                t = time.perf_counter()
                warm(obj)
                print(f"[OK  ] {label}: loaded in {load_s:.2f}s, warm-up inference {(time.perf_counter() - t) * 1000:.0f} ms")
            except Exception as exc:  # report, do not crash the doctor
                good = False
                print(f"[FAIL] {label}: {type(exc).__name__}: {exc}")

        probe("VLM", lambda: VLMS.create(config.vlm.backend, config=config), lambda v: v.warmup())
        probe("detector", lambda: DETECTORS.create(config.detector.backend, config=config), lambda d: d.warmup())
        print()
    print("RESULT:", "READY" if good else "NOT READY - fix the FAIL lines above")
    return 0 if good else 1


# ---------------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edgevlm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", help=f"YAML config (default {DEFAULT_CONFIG})")
        p.add_argument("--detector", help="override detector backend: yolo_onnx | cpp_cli")
        p.add_argument("--variant", help="override VLM ONNX variant suffix: '' | _fp16 | _int8 | _q4 | _q4f16 | _bnb4 | _uint8")
        p.add_argument("--llm-planner", action="store_true", help="let the VLM's LLM choose among legal actions")
        p.add_argument("--no-cache", action="store_true", help="disable the object memory")

    p = sub.add_parser("doctor", help="verify the setup")
    common(p)
    p.add_argument("--probe", action="store_true", help="also load each model and run one warm-up inference")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("describe", help="VLM only: ask a question about an image or crop")
    common(p)
    p.add_argument("--image", required=True)
    p.add_argument("--prompt", default="Describe this image in one sentence.")
    p.add_argument("--crop", help="x1,y1,x2,y2 pixel box to crop before asking")
    p.add_argument("--max-new-tokens", type=int)
    p.set_defaults(func=cmd_describe)
    p = sub.add_parser("run", help="run on one image")
    common(p)
    p.add_argument("--image", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--out")
    p.add_argument("--llm-goal", action="store_true", help="parse the prompt with the LLM (falls back to rules)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("video", help="run on a video file or folder of frames")
    common(p)
    p.add_argument("--source", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--every", type=int, default=1, help="process every Nth frame")
    p.add_argument("--max-frames", type=int)
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("benchmark", help="latency per stage")
    common(p)
    p.add_argument("--image", required=True)
    p.add_argument("--prompt", default="Find the cups and describe their color and condition")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.set_defaults(func=cmd_benchmark)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        return int(args.func(args))
    except EdgeVlmError as exc:
        print(f"\n[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
