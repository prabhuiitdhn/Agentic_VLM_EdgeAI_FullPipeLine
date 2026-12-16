"""Tiny draw.io toolkit: build pages from boxes/edges, write a multi-page .drawio, and render a PNG preview.

The preview is a rough re-draw (straight/elbow lines, same fonts) used only to check layout and text overflow;
the real, nicer rendering is draw.io itself.
"""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

from PIL import Image, ImageDraw, ImageFont

PALETTE = {  # name -> (fill, stroke, font colour)
    "blue": ("#dae8fc", "#6c8ebf", "#1a1a1a"),
    "green": ("#d5e8d4", "#82b366", "#1a1a1a"),
    "orange": ("#ffe6cc", "#d79b00", "#1a1a1a"),
    "purple": ("#e1d5e7", "#9673a6", "#1a1a1a"),
    "yellow": ("#fff2cc", "#d6b656", "#1a1a1a"),
    "red": ("#f8cecc", "#b85450", "#1a1a1a"),
    "gray": ("#f5f5f5", "#666666", "#1a1a1a"),
    "teal": ("#b0e3e6", "#0e8088", "#1a1a1a"),
    "white": ("#ffffff", "#666666", "#1a1a1a"),
    "dark": ("#2d3b4e", "#1b2533", "#ffffff"),
    "good": ("#d5e8d4", "#82b366", "#1a1a1a"),
    "mid": ("#fff2cc", "#d6b656", "#1a1a1a"),
    "bad": ("#f8cecc", "#b85450", "#1a1a1a"),
}
Anchor = Union[str, tuple, None]
_SIDES = {"l": (0.0, 0.5), "r": (1.0, 0.5), "t": (0.5, 0.0), "b": (0.5, 1.0)}


@dataclass
class Shape:
    id: str
    x: float
    y: float
    w: float
    h: float
    text: str
    kind: str
    size: int = 12
    shape: str = "rect"  # rect | ellipse | diamond | panel | text
    head: bool = True  # first line bold
    align: str = "center"
    valign: str = "middle"
    bold_all: bool = False
    color: Optional[str] = None
    dashed: bool = False


@dataclass
class Edge:
    src: str
    dst: str
    label: str = ""
    out: Anchor = None
    inn: Anchor = None
    dashed: bool = False
    color: str = "#555555"
    points: Sequence[tuple] = field(default_factory=tuple)
    width: float = 2.0
    arrow: str = "block"  # block | none | open | inherit (hollow triangle) | diamond
    label_pos: float = 0.5


class Page:
    def __init__(self, pid: str, name: str, w: int, h: int) -> None:
        self.pid, self.name, self.w, self.h = pid, name, w, h
        self.shapes: list[Shape] = []
        self.edges: list[Edge] = []

    def _id(self, i: str) -> str:
        return f"{self.pid}_{i}"

    def add(self, i: str, x, y, w, h, text, kind="blue", **kw) -> str:
        self.shapes.append(Shape(self._id(i), x, y, w, h, text, kind, **kw))
        return i

    def panel(self, i, x, y, w, h, title, kind="gray", size=14):
        return self.add(i, x, y, w, h, title, kind, size=size, shape="panel", head=False, align="left", valign="top")

    def box(self, i, x, y, w, h, text, kind="blue", **kw):
        return self.add(i, x, y, w, h, text, kind, **kw)

    def text(self, i, x, y, w, h, text, size=12, bold=False, color="#333333", align="left", valign="middle"):
        return self.add(i, x, y, w, h, text, "white", size=size, shape="text", head=False, bold_all=bold,
                        color=color, align=align, valign=valign)

    def edge(self, a, b, label="", **kw):
        self.edges.append(Edge(self._id(a), self._id(b), label, **kw))

    def by_id(self, sid: str) -> Shape:
        return next(s for s in self.shapes if s.id == sid)


# ------------------------------------------------------------------------------------------- XML
def _rich(s: Shape) -> str:
    lines = s.text.split("\n")
    out = []
    for n, line in enumerate(lines):
        esc = html.escape(line, quote=False)
        out.append(f"<b>{esc}</b>" if (s.bold_all or (s.head and n == 0 and len(lines) > 1)) else esc)
    return "<br>".join(out)


def _anchor_xy(sh: Shape, a: Anchor, toward: tuple[float, float]) -> tuple[float, float]:
    if isinstance(a, tuple):
        fx, fy = a
    elif a in _SIDES:
        fx, fy = _SIDES[a]
    else:  # auto: side facing the other end
        cx, cy = sh.x + sh.w / 2, sh.y + sh.h / 2
        dx, dy = toward[0] - cx, toward[1] - cy
        fx, fy = (_SIDES["r"] if dx > 0 else _SIDES["l"]) if abs(dx) / max(sh.w, 1) > abs(dy) / max(sh.h, 1) else (
            _SIDES["b"] if dy > 0 else _SIDES["t"])
    return sh.x + fx * sh.w, sh.y + fy * sh.h


def _shape_style(s: Shape) -> str:
    fill, stroke, font = PALETTE[s.kind]
    fontc = s.color or font
    base = f"whiteSpace=wrap;html=1;fontSize={s.size};fontColor={fontc};strokeColor={stroke};fillColor={fill};"
    al = f"align={s.align};verticalAlign={s.valign};"
    if s.shape == "text":
        return f"text;html=1;whiteSpace=wrap;strokeColor=none;fillColor=none;fontSize={s.size};fontColor={fontc};{al}" + (
            "fontStyle=1;" if s.bold_all else "") + "spacingLeft=4;spacingRight=4;"
    if s.shape == "panel":
        return (f"rounded=1;arcSize=2;{base}align=left;verticalAlign=top;spacingLeft=14;spacingTop=6;fontStyle=1;"
                f"dashed=1;dashPattern=6 4;strokeWidth=1.5;fillColor={fill};opacity=70;")
    extra = {"ellipse": "ellipse;", "diamond": "rhombus;", "rect": "rounded=1;arcSize=8;"}[s.shape]
    return (f"{extra}{base}{al}spacing=6;strokeWidth=1.8;" + ("dashed=1;" if s.dashed else "") +
            ("fontStyle=1;" if s.bold_all else ""))


def _edge_style(e: Edge, src: Shape, dst: Shape) -> str:
    def anc(prefix, a):
        if isinstance(a, tuple):
            return f"{prefix}X={a[0]};{prefix}Y={a[1]};{prefix}Dx=0;{prefix}Dy=0;"
        if a in _SIDES:
            fx, fy = _SIDES[a]
            return f"{prefix}X={fx};{prefix}Y={fy};{prefix}Dx=0;{prefix}Dy=0;"
        return ""

    end = {"block": "endArrow=block;endFill=1;", "none": "endArrow=none;", "open": "endArrow=open;endFill=0;",
           "inherit": "endArrow=block;endFill=0;endSize=12;", "diamond": "endArrow=diamondThin;endFill=1;endSize=12;"}[e.arrow]
    return ("edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;"
            f"strokeWidth={e.width};strokeColor={e.color};{end}fontSize=11;fontColor=#333333;"
            "labelBackgroundColor=#ffffff;" + ("dashed=1;" if e.dashed else "") + anc("exit", e.out) + anc("entry", e.inn))


def page_xml(p: Page) -> str:
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for s in p.shapes:
        cells.append(
            f'<mxCell id="{s.id}" value="{html.escape(_rich(s), quote=True)}" style="{_shape_style(s)}" vertex="1" parent="1">'
            f'<mxGeometry x="{s.x:g}" y="{s.y:g}" width="{s.w:g}" height="{s.h:g}" as="geometry"/></mxCell>')
    for n, e in enumerate(p.edges):
        src, dst = p.by_id(e.src), p.by_id(e.dst)
        pts = ""
        if e.points:
            pts = '<Array as="points">' + "".join(f'<mxPoint x="{x:g}" y="{y:g}"/>' for x, y in e.points) + "</Array>"
        cells.append(
            f'<mxCell id="{p.pid}_e{n}" value="{html.escape(e.label, quote=True)}" style="{_edge_style(e, src, dst)}" '
            f'edge="1" parent="1" source="{e.src}" target="{e.dst}"><mxGeometry relative="1" as="geometry">{pts}</mxGeometry></mxCell>')
    body = "".join(cells)
    return (f'<diagram id="{p.pid}" name="{html.escape(p.name, quote=True)}"><mxGraphModel dx="1422" dy="800" grid="1" gridSize="10" '
            f'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{p.w}" pageHeight="{p.h}" '
            f'math="0" shadow="0"><root>{body}</root></mxGraphModel></diagram>')


def write_drawio(pages: Sequence[Page], path: Path) -> None:
    path.write_text('<mxfile host="app.diagrams.net" agent="edgevlm-generator" version="24.0.0">' +
                    "".join(page_xml(p) for p in pages) + "</mxfile>", encoding="utf-8")


# --------------------------------------------------------------------------------------- preview
_SYMBOLS = set("✔✘◐●○◆▶■□✓✗▲")
_fonts: dict = {}


def _font(size: int, bold: bool, symbol: bool):
    key = (size, bold, symbol)
    if key not in _fonts:
        name = "seguisym.ttf" if symbol else ("segoeuib.ttf" if bold else "segoeui.ttf")
        _fonts[key] = ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
    return _fonts[key]


def _runs(text: str, size: int, bold: bool):
    run, sym = "", False
    for ch in text:
        is_sym = ch in _SYMBOLS
        if run and is_sym != sym:
            yield run, sym
            run = ""
        run, sym = run + ch, is_sym
    if run:
        yield run, sym


def _width(text: str, size: int, bold: bool) -> float:
    return sum(_font(size, bold, sym).getlength(r) for r, sym in _runs(text, size, bold))


def _wrap(text: str, size: int, bold: bool, max_w: float) -> list[str]:
    out: list[str] = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            trial = (cur + " " + word).strip()
            if cur and _width(trial, size, bold) > max_w:
                out.append(cur)
                cur = word
            else:
                cur = trial
        out.append(cur)
    return out


def render_preview(p: Page, path: Path, scale: float = 1.0) -> list[str]:
    img = Image.new("RGB", (int(p.w * scale), int(p.h * scale)), "white")
    d = ImageDraw.Draw(img)
    warnings: list[str] = []
    S = lambda v: v * scale

    def draw_text(x, y, text, size, bold, fill):
        cx = x
        for run, sym in _runs(text, size, bold):
            f = _font(int(size * scale), bold, sym)
            d.text((S(cx), S(y)), run, font=f, fill=fill)
            cx += _font(size, bold, sym).getlength(run)

    for s in p.shapes:
        fill, stroke, fontc = PALETTE[s.kind]
        fontc = s.color or fontc
        box = [S(s.x), S(s.y), S(s.x + s.w), S(s.y + s.h)]
        if s.shape == "panel":
            d.rounded_rectangle(box, 6, fill="#fcfcfc", outline=stroke, width=1)
        elif s.shape == "ellipse":
            d.ellipse(box, fill=fill, outline=stroke, width=2)
        elif s.shape == "diamond":
            cx, cy = s.x + s.w / 2, s.y + s.h / 2
            d.polygon([(S(cx), S(s.y)), (S(s.x + s.w), S(cy)), (S(cx), S(s.y + s.h)), (S(s.x), S(cy))], fill=fill, outline=stroke)
        elif s.shape == "rect":
            d.rounded_rectangle(box, 8, fill=fill, outline=stroke, width=2)
        if not s.text:
            continue
        usable = s.w - 14 if s.shape not in ("diamond", "ellipse") else s.w * 0.62
        if s.shape == "panel":
            lines = _wrap(s.text, s.size, True, s.w - 28)
            for n, line in enumerate(lines):
                draw_text(s.x + 14, s.y + 6 + n * s.size * 1.35, line, s.size, True, "#333333")
            continue
        lines_meta = []
        for n, para in enumerate(s.text.split("\n")):
            bold = s.bold_all or (s.head and n == 0 and "\n" in s.text)
            for line in _wrap(para, s.size, bold, usable):
                lines_meta.append((line, bold))
        lh = s.size * 1.32
        total = lh * len(lines_meta)
        limit = s.h * (0.62 if s.shape in ("diamond", "ellipse") else 1.0) - 8
        if total > limit + 1 and s.shape != "text":
            warnings.append(f"OVERFLOW {s.id}: text {total:.0f}px > box {limit:.0f}px  ({s.text[:40]!r})")
        if s.shape == "text" and total > s.h + 2:
            warnings.append(f"OVERFLOW(text) {s.id}: {total:.0f}px > {s.h:.0f}px ({s.text[:40]!r})")
        y0 = s.y + (4 if s.valign == "top" else (s.h - total) / 2)
        for n, (line, bold) in enumerate(lines_meta):
            w = _width(line, s.size, bold)
            x0 = s.x + (s.w - w) / 2 if s.align == "center" else s.x + 6
            draw_text(x0, y0 + n * lh, line, s.size, bold, fontc)

    for e in p.edges:
        a, b = p.by_id(e.src), p.by_id(e.dst)
        ca = (a.x + a.w / 2, a.y + a.h / 2)
        cb = (b.x + b.w / 2, b.y + b.h / 2)
        p0 = _anchor_xy(a, e.out, e.points[0] if e.points else cb)
        p1 = _anchor_xy(b, e.inn, e.points[-1] if e.points else ca)
        if e.points:
            poly = [p0, *e.points, p1]
        elif e.out in _SIDES and e.inn in _SIDES:
            ho, hi = e.out in "lr", e.inn in "lr"
            if ho and hi and abs(p0[1] - p1[1]) > 1:
                mx = (p0[0] + p1[0]) / 2
                poly = [p0, (mx, p0[1]), (mx, p1[1]), p1]
            elif not ho and not hi and abs(p0[0] - p1[0]) > 1:
                my = (p0[1] + p1[1]) / 2
                poly = [p0, (p0[0], my), (p1[0], my), p1]
            elif ho != hi:
                poly = [p0, (p1[0], p0[1]), p1] if ho else [p0, (p0[0], p1[1]), p1]
            else:
                poly = [p0, p1]
        else:
            poly = [p0, p1]
        pts = [(S(x), S(y)) for x, y in poly]
        col = e.color
        if e.dashed:
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                L = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1)
                n = int(L // 10)
                for k in range(0, n, 2):
                    t1, t2 = k / n, min((k + 1) / n, 1)
                    d.line([(x1 + (x2 - x1) * t1, y1 + (y2 - y1) * t1), (x1 + (x2 - x1) * t2, y1 + (y2 - y1) * t2)], fill=col, width=2)
        else:
            d.line(pts, fill=col, width=max(1, int(e.width)))
        if e.arrow != "none" and len(pts) >= 2:
            (x1, y1), (x2, y2) = pts[-2], pts[-1]
            L = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1)
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            sz = 10
            tri = [(x2, y2), (x2 - ux * sz - uy * sz / 2, y2 - uy * sz + ux * sz / 2), (x2 - ux * sz + uy * sz / 2, y2 - uy * sz - ux * sz / 2)]
            d.polygon(tri, fill=(col if e.arrow != "inherit" else "white"), outline=col)
        if e.label:
            mid = pts[len(pts) // 2] if len(pts) % 2 == 0 else pts[len(pts) // 2]
            if len(pts) >= 2:
                i = max(0, min(len(pts) - 2, int((len(pts) - 1) * e.label_pos)))
                mid = ((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2)
            lw = _width(e.label, 11, False)
            d.rectangle([mid[0] - lw / 2 - 2, mid[1] - 8, mid[0] + lw / 2 + 2, mid[1] + 8], fill="white")
            d.text((mid[0] - lw / 2, mid[1] - 8), e.label, font=_font(11, False, False), fill="#333333")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)

    # geometry sanity: non-panel shapes must not overlap each other
    solids = [s for s in p.shapes if s.shape not in ("panel", "text")]
    for i, a in enumerate(solids):
        for b in solids[i + 1:]:
            if a.x < b.x + b.w - 1 and b.x < a.x + a.w - 1 and a.y < b.y + b.h - 1 and b.y < a.y + a.h - 1:
                warnings.append(f"OVERLAP {a.id} <> {b.id}")
    return warnings
