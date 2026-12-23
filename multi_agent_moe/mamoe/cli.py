"""Command line:  python -m mamoe <doctor|run|eval> ...   (run from the multi_agent_moe folder)"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import cv2

from mamoe.config import ROOT, load_config
from mamoe.regions import regions_from_detector, regions_from_file, whole_image

DEFAULT_CONFIG = "configs/default.yaml"


def get_regions(args: argparse.Namespace, image):
    """Regions come from the real YOLOX detector by default; --boxes FILE uses hand-written boxes; --no-detect = whole image."""
    detect = getattr(args, "detect", None)
    if detect is None:
        detect = not getattr(args, "boxes", None)
    if detect:
        labels = [x.strip() for x in args.labels.split(",")] if args.labels else None
        return regions_from_detector(image, args.det_conf, args.max_regions, labels, threads=getattr(args, "threads", 0))
    return regions_from_file(args.boxes) if args.boxes else whole_image(image)


def cmd_doctor(args: argparse.Namespace) -> int:
    import importlib

    from mamoe import adapters

    ok = True
    for mod in ("numpy", "cv2", "pydantic", "yaml", "onnxruntime", "transformers", "PIL"):
        try:
            m = importlib.import_module(mod)
            print(f"[OK  ] import {mod} {getattr(m, '__version__', '')}")
        except ImportError:
            ok = False
            print(f"[FAIL] import {mod}  -> pip install {mod}")
    det = adapters._PARENT / "models" / "detector" / "yolox_tiny.onnx"
    print(f"[{'OK  ' if det.exists() else 'WARN'}] detector {det.name}" + ("" if det.exists() else "  (only needed for --detect) -> python scripts/fetch_detector.py"))
    try:
        d = adapters.find_vlm_dir(load_config(args.config).vlm_model_dir)
        print(f"[OK  ] SmolVLM folder: {d}")
        cfg = load_config(args.config)
        for e in cfg.experts:
            if e.kind == "vlm":
                for stem, var in (("vision_encoder", e.vision_variant), ("embed_tokens", e.embed_variant), ("decoder_model_merged", e.decoder_variant)):
                    f = d / "onnx" / f"{stem}{var}.onnx"
                    print(f"[{'OK  ' if f.exists() else 'FAIL'}]   {e.name}: {f.name}")
                    ok &= f.exists()
    except FileNotFoundError as exc:
        ok = False
        print(f"[FAIL] {exc}")
    print("RESULT:", "READY" if ok else "NOT READY")
    return 0 if ok else 1


def cmd_run(args: argparse.Namespace) -> int:
    from mamoe.factory import build_experts
    from mamoe.report import annotate, render_mermaid, render_transcript_md
    from mamoe.system import MultiAgentSystem

    overrides: dict = {"routing": {}}
    if args.mode:
        overrides["routing"]["mode"] = args.mode
    if args.k:
        overrides["routing"]["k"] = args.k
    if args.threads:
        overrides["intra_op_threads"] = args.threads
    if args.budget_ms:
        overrides["latency_budget_ms"] = args.budget_ms
    config = load_config(args.config, overrides)
    image = cv2.imread(args.image)
    if image is None:
        print(f"[FAIL] cannot read image {args.image}")
        return 2
    regions = get_regions(args, image)
    if not regions:
        print("[WARN] no regions to analyse (detector found nothing above the confidence threshold)")
        return 0
    print(f"{len(regions)} region(s): " + ", ".join(f"#{r.id} {r.label}" for r in regions))
    t = time.perf_counter()
    system = MultiAgentSystem(build_experts(config), config)
    print(f"experts loaded in {time.perf_counter() - t:.1f}s: {[e.name for e in system.experts]}")
    report = system.run(image, regions, [a.strip() for a in args.aspects.split(",") if a.strip()], budget_ms=config.latency_budget_ms)

    print()
    for r in report.regions:
        print(f"#{r.id} {r.label}: {r.caption}" + ("  [synthesised]" if r.synthesized else ""))
        for aspect, a in r.attributes.items():
            extra = (f" dissent={a['dissent']}" if a["dissent"] else "") + (f" changed_their_mind={a['changed_their_mind']}" if a["changed_their_mind"] else "")
            print(f"     {aspect:9} = {a['value']!s:12} conf {a['confidence']:.2f} agree {a['agreement']:.2f} "
                  f"support={a['support']} rounds={a['debate_rounds']}{' CONTESTED' if a['contested'] else ''}{' DEGRADED' if a['degraded'] else ''}{extra}")
        for flag in r.flags:
            print(f"     ! {flag}")
    m = report.metrics
    print(f"\nmessages={m['messages_total']} jobs={m['jobs']} debated={m['jobs_with_debate']} contested={m['contested']} degraded={m['degraded_jobs']} "
          f"extra_agents={m['escalations']} peer_stances={m['stance_messages']} minds_changed={m['conversions']} "
          f"charged={m['charged_ms_total']} ms wall={m['wall_ms']} ms")
    print("experts:", json.dumps(m["expert_stats"]))
    print("gate reliability:", json.dumps(report.reliability))

    out = Path(args.out or ROOT / "outputs")
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    (out / f"{stem}_report.json").write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
    first_job = f"{report.regions[0].id}:{args.aspects.split(',')[0].strip()}" if report.regions else None
    (out / f"{stem}_transcript.md").write_text(
        f"# Agent conversation for {stem}\n\n## Sequence diagram (first job {first_job})\n\n```mermaid\n{render_mermaid(report, first_job)}\n```\n\n"
        f"## Full transcript ({m['messages_total']} messages)\n\n{render_transcript_md(report)}\n", encoding="utf-8")
    cv2.imwrite(str(out / f"{stem}_annotated.png"), annotate(image, report))
    from mamoe.usage_log import write_logs

    paths = write_logs([report], out, stem, {"mode": config.routing.mode, "k": config.routing.k, "regions": len(regions),
                                             "aspects": args.aspects, "experts": [e.name for e in system.experts]})
    print(f"\nsaved: {out / (stem + '_report.json')}\n       {out / (stem + '_transcript.md')}\n       {out / (stem + '_annotated.png')}")
    print(f"LOGS : {paths['usage_md']}\n       {paths['jsonl']}\n       {paths['csv']} (one row appended per run)")
    if args.show_transcript:
        print("\n" + render_transcript_md(report, job=first_job))
    return 0


def cmd_stream(args: argparse.Namespace) -> int:
    """Real-time run on a (synthetic) camera stream under a latency budget, optionally on an emulated small CPU."""
    import psutil

    from mamoe.factory import build_experts
    from mamoe.realtime import RealtimePipeline, TemporalCache, run_stream, synthetic_stream
    from mamoe.system import MultiAgentSystem
    from mamoe.usage_log import write_logs

    if args.cpus:  # emulate a small device: only N logical CPUs, spread across physical cores (even indices on Intel HT)
        cpus = [2 * i for i in range(args.cpus)] if 2 * args.cpus <= psutil.cpu_count() else list(range(args.cpus))
        psutil.Process().cpu_affinity(cpus)
        print(f"[tiny-CPU emulation] process restricted to logical CPUs {cpus} (frequency, cache and memory of this laptop still apply)")
    threads = args.threads or (args.cpus or 0)
    config = load_config(args.config, {"intra_op_threads": threads} if threads else None)
    images = [cv2.imread(p.strip()) for p in args.images.split(",")]
    if any(i is None for i in images):
        print("[FAIL] cannot read one of the images")
        return 2
    labels = [x.strip() for x in args.labels.split(",")] if args.labels else None
    provider = lambda img: regions_from_detector(img, args.det_conf, args.max_regions, labels, threads=threads)

    t = time.perf_counter()
    system = MultiAgentSystem(build_experts(config), config)
    provider(images[0])  # warm the detector
    warm_regions = provider(images[0])[:1]
    if warm_regions:     # warm the agents, then forget their answers so the measured run pays real cost
        system.run(images[0], warm_regions, [a.strip() for a in args.aspects.split(",")], with_caption=False)
        for e in system.experts:
            for attr in ("_memo", "_assess_memo"):
                getattr(e, attr, {}).clear()
        system.reliability.stats.clear()
    print(f"experts + detector loaded and warmed in {time.perf_counter() - t:.1f}s; threads={threads or 'auto'}")

    pipe = RealtimePipeline(system, [a.strip() for a in args.aspects.split(",")], provider, frame_budget_ms=args.budget_ms,
                            cache=None if args.no_cache else TemporalCache(ttl_frames=args.ttl))
    stream = synthetic_stream(images, args.frames, args.switch_every, args.noise)
    s = run_stream(pipe, stream, args.fps, args.slo_ms)

    done = sorted((r for r in pipe.results), key=lambda r: r.frame_id)
    print("\nframe  status     latency  queue  detector  agents  cache  degraded")
    for r in done:
        if r.dropped:
            print(f"{r.frame_id:>5}  DROPPED")
        else:
            print(f"{r.frame_id:>5}  done    {r.latency_ms:>8.0f} {r.queue_ms:>6.0f} {r.detector_ms:>8.0f}  {r.agent_regions:>6} {r.cache_hits:>6}  {'yes' if r.degraded else ''}")
    print("\nSUMMARY " + json.dumps(s, indent=2))
    out = Path(args.out or ROOT / "outputs")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"cpus{args.cpus or 'all'}_thr{threads or 'auto'}_b{int(args.budget_ms) if args.budget_ms else 'none'}"
    (out / "logs" / f"stream_{tag}.json").write_text(json.dumps({"args": vars(args), "summary": s}, indent=2, default=str), encoding="utf-8")
    reports = [r.report for r in done if r.report is not None]
    if reports:
        write_logs(reports, out, f"stream_{tag}", {"mode": config.routing.mode, "k": config.routing.k, "regions": s["regions_seen"],
                                                  "budget_ms": args.budget_ms, "cpus": args.cpus, "threads": threads})
    print(f"\nlogs: {out / 'logs' / ('stream_' + tag + '.json')}")
    return 0


def cmd_dataset(args: argparse.Namespace) -> int:
    from mamoe import realdata

    cfg = load_config(args.config).dataset
    if args.action == "build":
        s = realdata.build_sample(cfg)
        print(f"candidates with a trustworthy colour label: {s['n_candidates']}  ->  sample of {s['n']} (seed {s['seed']})")
        print("by colour   :", s["by_color"])
        print("by category :", s["by_category"])
        print("sample file :", realdata.sample_path(cfg), "| images cached in", realdata.cache_dir(cfg) / "images")
    items = realdata.load_sample(cfg)
    sheet = realdata.audit_sheet(items, ROOT / "docs" / "diagrams" / "coco_sample_audit.png", n=args.audit_n)
    print(f"audit contact sheet ({min(args.audit_n, len(items))} crops): {sheet}   <- LOOK at it: labels are a silver standard")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from mamoe.evaluation import run_evaluation

    return run_evaluation(args.config, Path(args.out or ROOT / "outputs"), args.images_dir, args.stress, args.threads, args.detector, args.coco)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="mamoe", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("doctor", help="check packages and model files")
    d.add_argument("--config", default=DEFAULT_CONFIG)
    d.set_defaults(fn=cmd_doctor)
    r = sub.add_parser("run", help="run the multi-agent system on one image")
    r.add_argument("--image", required=True)
    r.add_argument("--boxes", help="JSON file with [{label, bbox}]; omit = whole image (or use --detect)")
    r.add_argument("--detect", action="store_true", default=None, help="regions from the real YOLOX detector (DEFAULT when no --boxes is given)")
    r.add_argument("--no-detect", dest="detect", action="store_false", help="analyse the whole image as one region instead of detecting objects")
    r.add_argument("--labels", help="with --detect: only these classes, e.g. car,person")
    r.add_argument("--max-regions", type=int, default=6, help="with --detect: analyse at most N objects (most important first)")
    r.add_argument("--det-conf", type=float, default=0.3, help="with --detect: detector confidence threshold")
    r.add_argument("--threads", type=int, default=0, help="ONNX Runtime threads (0 = auto; see docs: 4 is a good trade-off)")
    r.add_argument("--budget-ms", type=float, help="latency budget: agents degrade (fewer experts, no debate) instead of overrunning")
    r.add_argument("--aspects", default="color,position,size", help="comma list: color,text,condition,material,shape,features,position,size")
    r.add_argument("--mode", help="topk | dense | single:<expert>")
    r.add_argument("--k", type=int)
    r.add_argument("--config", default=DEFAULT_CONFIG)
    r.add_argument("--out")
    r.add_argument("--show-transcript", action="store_true", help="print the conversation of the first job")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("stream", help="real-time: run on a (synthetic) camera stream under a latency budget")
    s.add_argument("--images", required=True, help="comma-separated still images replayed as a camera (scene switches every --switch-every)")
    s.add_argument("--frames", type=int, default=30)
    s.add_argument("--fps", type=float, default=5.0, help="camera rate; the worker drops frames it cannot keep up with")
    s.add_argument("--switch-every", type=int, default=0, help="switch to the next image every N frames (0 = never)")
    s.add_argument("--noise", type=float, default=3.0, help="sensor noise sigma added to every frame")
    s.add_argument("--budget-ms", type=float, help="per-frame agent budget (degrade instead of overrun)")
    s.add_argument("--slo-ms", type=float, help="end-to-end latency objective used to count misses")
    s.add_argument("--threads", type=int, default=0)
    s.add_argument("--cpus", type=int, default=0, help="emulate a small CPU: restrict the process to N logical CPUs")
    s.add_argument("--ttl", type=int, default=15, help="temporal cache: re-verify an object after N frames")
    s.add_argument("--no-cache", action="store_true")
    s.add_argument("--aspects", default="color,position")
    s.add_argument("--labels", default="car,person")
    s.add_argument("--max-regions", type=int, default=4)
    s.add_argument("--det-conf", type=float, default=0.3)
    s.add_argument("--config", default=DEFAULT_CONFIG)
    s.add_argument("--out")
    s.add_argument("--tag")
    s.set_defaults(fn=cmd_stream)
    ds = sub.add_parser("dataset", help="real open-source evaluation data (COCO val2017, colour from human captions)")
    ds.add_argument("action", choices=["build", "audit"], help="build = pick the sample + download images; audit = only redraw the contact sheet")
    ds.add_argument("--audit-n", type=int, default=30)
    ds.add_argument("--config", default=DEFAULT_CONFIG)
    ds.set_defaults(fn=cmd_dataset)
    e = sub.add_parser("eval", help="ablation: single experts vs dense ensemble vs sparse MoE")
    e.add_argument("--config", default=DEFAULT_CONFIG)
    e.add_argument("--images-dir", default=r"D:\innovation\Staff_VLM\inference_c++\input_images")
    e.add_argument("--out")
    e.add_argument("--stress", action="store_true", help="add dark / fog / blur variants of the real crops")
    e.add_argument("--coco", action="store_true", help="use the real COCO sample (python -m mamoe dataset build) instead of the local photos + synthetic shapes")
    e.add_argument("--detector", action="store_true", help="end-to-end: boxes come from the real YOLOX detector (a miss counts as wrong)")
    e.add_argument("--threads", type=int, default=0, help="ONNX Runtime threads (0 = auto)")
    e.set_defaults(fn=cmd_eval)
    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
