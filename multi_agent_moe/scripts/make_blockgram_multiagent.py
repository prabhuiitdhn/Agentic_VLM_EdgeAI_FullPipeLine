"""Generate blockgram_multiagent.drawio (multi-page, editable in draw.io) + PNG previews for layout checking.

    python scripts/make_blockgram_multiagent.py     # -> blockgram_multiagent.drawio and outputs/diagram_preview/*.png
    python scripts/export_drawio_png.py             # -> big, sharp PNGs of every page in docs/diagrams/drawio/
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgram_multiagent_pages import PAGES  # noqa: E402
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
    target = ROOT / "blockgram_multiagent.drawio"
    write_drawio(pages, target)
    print(f"wrote {target}  pages={len(pages)}  layout warnings={bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
