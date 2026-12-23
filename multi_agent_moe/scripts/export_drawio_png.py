"""Export every page of blockgram.drawio to a high-resolution PNG using draw.io's OWN renderer (offline).

How: the draw.io VS Code extension ships `viewer-static.min.js`; we load each page in headless Edge/Chrome through that
viewer and take a 2x screenshot, then trim the white border. No network, no extra installs.

    python scripts/export_blockgram_png.py [--scale 2] [--out docs/diagrams]
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/chromium", "/usr/bin/google-chrome"]


def find_viewer() -> Path:
    base = Path.home() / ".vscode" / "extensions"
    for ext in sorted(base.glob("hediet.vscode-drawio*"), reverse=True):
        js = ext / "drawio" / "src" / "main" / "webapp" / "js" / "viewer-static.min.js"
        if js.exists():
            return js
    sys.exit("draw.io viewer not found: install the 'Draw.io Integration' VS Code extension (hediet.vscode-drawio).")


def find_browser() -> str:
    for b in BROWSERS:
        if Path(b).exists():
            return b
    sys.exit("No Edge/Chrome found for headless rendering.")


def trim(path: Path, margin: int) -> None:
    img = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()
    if bbox:
        x1, y1, x2, y2 = bbox
        img = img.crop((max(0, x1 - margin), max(0, y1 - margin), min(img.width, x2 + margin), min(img.height, y2 + margin)))
    img.save(path, optimize=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=ROOT / "blockgram_multiagent.drawio")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "diagrams" / "drawio")
    ap.add_argument("--scale", type=float, default=3.0)
    args = ap.parse_args()

    viewer, browser = find_viewer(), find_browser()
    args.out.mkdir(parents=True, exist_ok=True)
    pages = ET.parse(args.source).getroot().findall("diagram")
    with tempfile.TemporaryDirectory() as tmp:
        for n, page in enumerate(pages, 1):
            name = page.get("name", f"page{n}")
            w = int(float(page.find("mxGraphModel").get("pageWidth", 1700)))
            h = int(float(page.find("mxGraphModel").get("pageHeight", 1200)))
            xml = "<mxfile>" + ET.tostring(page, encoding="unicode") + "</mxfile>"
            cfg = {"highlight": "#0000ff", "nav": False, "resize": False, "toolbar": "", "lightbox": False, "xml": xml, "page": 0}
            doc = (f"<!doctype html><html><head><meta charset='utf-8'><style>html,body{{margin:0;background:#fff}}</style></head><body>"
                   f"<div class='mxgraph' style='margin:0;padding:10px' data-mxgraph=\"{html.escape(json.dumps(cfg), quote=True)}\"></div>"
                   f"<script src='{viewer.as_uri()}'></script></body></html>")
            page_html = Path(tmp) / f"p{n}.html"
            page_html.write_text(doc, encoding="utf-8")
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            png = args.out / f"{n:02d}_{slug}.png"
            cmd = [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files",
                   f"--force-device-scale-factor={args.scale}", f"--window-size={w + 80},{h + 120}", "--virtual-time-budget=10000",
                   f"--screenshot={png}", page_html.as_uri()]
            try:
                subprocess.run(cmd, capture_output=True, timeout=45, check=False)
            except subprocess.TimeoutExpired:
                pass  # headless Edge sometimes lingers after writing the screenshot; run() already killed it
            if not png.exists():
                print(f"[FAIL] page {n}: no screenshot produced")
                return 1
            trim(png, int(24 * args.scale))
            with Image.open(png) as im:
                print(f"[OK] {png.name}  {im.width}x{im.height}px  {png.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
