"""Command line: doctor (what will run and what is missing), run (image + question), plan (severity policy table)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from amba_vlm.config import load_config


def _cfg(args):
    return load_config(args.config)


def cmd_doctor(args) -> int:
    from amba_vlm.sdk import SdkUnavailableError, prepare_sdk

    cfg = _cfg(args)
    paths = cfg.resolve_env()
    print(f"config            : {args.config or os.environ.get('AMBA_VLM_CONFIG') or 'config/amba_vlm.yaml'}")
    print(f"backend setting   : {os.environ.get('AMBA_VLM_BACKEND') or cfg.backend}")
    print(f"sdk root          : {cfg.sdk_root() or '(not set)'}")
    try:
        prepare_sdk(cfg)
        print(f"[OK  ] SDK binding '{cfg.sdk.python_module}' imports")
    except SdkUnavailableError as exc:
        print(f"[WARN] SDK binding not importable: {exc}")
    ok = True
    for key, p in paths.items():
        exists = Path(p).exists()
        note = "" if exists else "  (on the board these must exist; for the PC emulator they are ignored except the tokenizer)"
        print(f"[{'OK  ' if exists else 'MISS'}] {key:9} {p}{note}")
        ok &= exists or key != "tokenizer"
    onnx_dir = Path(cfg.resolve(cfg.emulator.onnx_dir)) / "onnx"
    print(f"[{'OK  ' if onnx_dir.exists() else 'MISS'}] emulator ONNX folder {onnx_dir}")
    print("RESULT:", "READY" if ok else "NOT READY")
    return 0 if ok else 1


def cmd_run(args) -> int:
    import cv2

    from amba_vlm.host import bgr_to_rgb
    from amba_vlm.pipeline import VLMAmbaFwk

    cfg = _cfg(args)
    fwk = VLMAmbaFwk(cfg)
    if args.backend:
        from amba_vlm.sdk import make_backend_factory

        factory, name = make_backend_factory(cfg, args.backend)
        fwk = VLMAmbaFwk(cfg, backend_factory=factory)
        fwk.backend_name = name
    print(f"backend: {fwk.backend_name}")
    rc = fwk.vlm_amba_init()
    if rc != 0:
        print(f"[FAIL] vlm_amba_init returned {rc}")
        return rc
    img = cv2.imread(args.image)
    if img is None:
        print(f"[FAIL] cannot read {args.image}")
        return 2
    rc = fwk.vlm_amba_main(bgr_to_rgb(img), args.question, args.max_new_tokens)
    print(f"return code: {rc}")
    print(f"answer     : {fwk.get_text()!r}")
    print("timings    :", json.dumps({k: round(v, 1) for k, v in fwk.stats.items()}))
    return rc


def cmd_plan(args) -> int:
    from amba_vlm.severity import LEVELS, SeverityPlanner

    cfg = _cfg(args)
    planner = SeverityPlanner(cfg)
    lm = planner.latency
    print(f"latency model (PLACEHOLDERS until measured on the board): vision {lm.vision_ms:.0f} ms, decoder step {lm.step_ms:.0f} ms, "
          f"prefill {lm.prefill_ms():.0f} ms for {lm.prompt_tokens} prompt tokens\n")
    print(f"{'severity':9} {'budget':>8}  {'action':14} {'tokens':>6} {'est ms':>8}  act_now  reason")
    for sev in reversed(LEVELS):
        p = planner.plan(sev)
        print(f"{p.severity:9} {p.budget_ms:8.0f}  {p.action:14} {p.max_new_tokens:6d} {p.est_ms:8.0f}  {str(p.act_now):7}  {p.reason}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="amba_vlm", description=__doc__)
    ap.add_argument("--config", help="YAML config (default: env AMBA_VLM_CONFIG, else config/amba_vlm.yaml)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    r = sub.add_parser("run")
    r.add_argument("--image", required=True)
    r.add_argument("--question", default="Describe this object in one short sentence.")
    r.add_argument("--max-new-tokens", type=int)
    r.add_argument("--backend", choices=["sdk", "onnx_emulator"], help="force a backend (default: config / AMBA_VLM_BACKEND / auto)")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("plan").set_defaults(fn=cmd_plan)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
