"""Generate blockgram.drawio (multi-page) for the EdgeVLM project + PNG previews for layout checking.

    python scripts/make_blockgram.py            # writes blockgram.drawio and outputs/diagram_preview/*.png

Every number on the diagrams is a measured value from docs/BENCHMARKS.md or a fact read from the code/config.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgram_pages import PAGES  # noqa: E402
from drawio_lib import render_preview, write_drawio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    pages = [f() for f in PAGES]
    out_dir = ROOT / "outputs" / "diagram_preview"
    bad = 0
    for pg in pages:
        for w in render_preview(pg, out_dir / f"{pg.pid}.png"):
            print(f"[{pg.pid}] " + w.encode("ascii", "replace").decode())
            bad += 1
    write_drawio(pages, ROOT / "blockgram.drawio")
    print(f"wrote {ROOT / 'blockgram.drawio'}  pages={len(pages)}  layout warnings={bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
