"""Replay one stress item under the debate config and print the agents' conversation.

Used to explain WHY debate flipped a correct vote-only answer to a wrong one (see docs/04_LIMITATIONS_AND_BOTTLENECKS.md).
    python scripts/why_debate_flipped.py "taxi (yellow car) [dark]"
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json  # noqa: E402

from mamoe.config import load_config  # noqa: E402
from mamoe.evaluation import CONFIGS, build_items  # noqa: E402
from mamoe.factory import build_experts  # noqa: E402
from mamoe.report import render_transcript_md  # noqa: E402
from mamoe.system import MultiAgentSystem  # noqa: E402


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else "taxi (yellow car) [dark]"
    images = sys.argv[2] if len(sys.argv) > 2 else r"D:\innovation\Staff_VLM\inference_c++\input_images"
    items = [i for i in build_items(images, stress=True) if i.name == target]
    if not items:
        print("no such item")
        return 1
    base = load_config(str(ROOT / "configs" / "default.yaml"), {"intra_op_threads": 4})
    experts = build_experts(base)
    for name in ("MoE top-2 INPUT-AWARE gate", "MoE top-2 INPUT-AWARE, vote only"):
        ov = dict(CONFIGS[name])
        qa = ov.pop("quality_aware", True)
        for e in experts:
            if hasattr(e, "quality_aware"):
                e.quality_aware = qa
        raw = json.loads(base.model_dump_json())
        cfg = load_config(None, {**raw, **{k: {**raw[k], **v} for k, v in ov.items()}})
        rep = MultiAgentSystem(experts, cfg).run(items[0].image, [items[0].region], ["color"], with_caption=False)
        a = rep.regions[0].attributes["color"]
        print(f"\n===== {name}: {a['value']} (conf {a['confidence']}, rounds {a['debate_rounds']}, support {a['support']}, dissent {a['dissent']}, changed_mind {a['changed_their_mind']})")
        print(render_transcript_md(rep).encode("ascii", "replace").decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
