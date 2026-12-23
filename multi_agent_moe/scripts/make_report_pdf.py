"""Build the final PDF guide: HTML (A4 landscape) -> PDF through headless Edge. Uses the figures already drawn.

    python scripts/make_report_pdf.py     # -> docs/Multi_Agent_MoE_Interview_Guide.pdf
Needs: docs/diagrams/fig*.png (scripts/make_report_figures.py), docs/diagrams/drawio/*.png (scripts/export_drawio_png.py),
outputs/eval_coco_detector.json (python -m mamoe eval --coco --detector) and outputs/eval_stress_detector.json, optional outputs/venice/*.
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "docs" / "diagrams"
OUT_PDF = ROOT / "docs" / "Multi_Agent_MoE_Interview_Guide.pdf"
HTML_PATH = ROOT / "docs" / "_guide.html"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]

CSS = """
@page { size: A4 landscape; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Segoe UI', Arial, sans-serif; color: #1f2937; font-size: 10.5pt; }
.page { width: 297mm; height: 210mm; padding: 9mm 11mm 8mm 11mm; page-break-after: always; position: relative; overflow: hidden; }
.bar { background: #2d3b4e; color: #fff; padding: 3.2mm 5mm; border-radius: 2mm; font-size: 15pt; font-weight: 700; display: flex; justify-content: space-between; align-items: baseline; }
.bar small { font-size: 9pt; font-weight: 400; opacity: .8; }
.fig { display: block; margin: 3mm auto 2mm; max-width: 100%; border: 1px solid #e5e7eb; border-radius: 2mm; }
.cols { display: flex; gap: 4mm; margin-top: 2mm; }
.col { flex: 1; border-radius: 2mm; padding: 2.4mm 3.2mm; font-size: 9.3pt; line-height: 1.32; }
.col h4 { margin: 0 0 1mm; font-size: 9.5pt; text-transform: uppercase; letter-spacing: .04em; }
.col ul { margin: 0; padding-left: 4mm; } .col li { margin: .4mm 0; }
.c1 { background: #eff6ff; } .c1 h4 { color: #1d4ed8; }
.c2 { background: #fef3c7; } .c2 h4 { color: #b45309; }
.c3 { background: #ecfdf5; } .c3 h4 { color: #047857; }
.c4 { background: #fef2f2; } .c4 h4 { color: #b91c1c; }
.foot { position: absolute; bottom: 3mm; left: 11mm; right: 11mm; font-size: 7.5pt; color: #9ca3af; display: flex; justify-content: space-between; }
table { border-collapse: collapse; width: 100%; font-size: 9.3pt; }
th { background: #2d3b4e; color: #fff; text-align: left; padding: 2mm 2.5mm; }
td { padding: 1.9mm 2.5mm; border-bottom: 1px solid #e5e7eb; vertical-align: top; }
tr.me td { background: #fef9c3; font-weight: 600; }
td.k { font-weight: 700; background: #f3f4f6; }
code, pre { font-family: Consolas, 'Courier New', monospace; font-size: 8.8pt; }
pre { background: #111827; color: #e5e7eb; padding: 3mm; border-radius: 2mm; margin: 1.5mm 0; white-space: pre-wrap; line-height: 1.35; }
.cover { background: linear-gradient(135deg, #1e293b 0%, #334155 55%, #0f766e 100%); color: #fff; padding: 22mm 20mm; }
.cover h1 { font-size: 34pt; margin: 14mm 0 3mm; line-height: 1.1; } .cover h2 { font-weight: 400; font-size: 15pt; opacity: .9; margin: 0 0 12mm; }
.pill { display: inline-block; border: 1px solid rgba(255,255,255,.45); border-radius: 20mm; padding: 1.4mm 4mm; margin: 0 2mm 2mm 0; font-size: 10pt; }
.big { font-size: 20pt; font-weight: 800; } .kpi { flex: 1; border-radius: 2mm; padding: 3mm; background: #f3f4f6; text-align: center; } .kpi small { display: block; color: #6b7280; font-size: 8.5pt; }
h3 { margin: 3mm 0 1.5mm; font-size: 12pt; } p { margin: 1.4mm 0; line-height: 1.38; }
.warn { background: #fef2f2; border-left: 1.5mm solid #dc2626; padding: 2mm 3mm; font-size: 9.5pt; margin: 2mm 0; }
.good { background: #ecfdf5; border-left: 1.5mm solid #059669; padding: 2mm 3mm; font-size: 9.5pt; margin: 2mm 0; }
.grid2 { display: flex; gap: 5mm; } .grid2 > div { flex: 1; }
.thumb { width: 100%; border: 1px solid #e5e7eb; border-radius: 2mm; }
.strip { display: flex; align-items: center; gap: 2mm; margin: 2.5mm 0 1mm; }
.chip { flex: 1; text-align: center; padding: 2mm 1mm; border-radius: 2mm; background: #e5e7eb; color: #6b7280; font-size: 9pt; font-weight: 600; }
.chip.on { background: #dc2626; color: #fff; box-shadow: 0 0 0 1.2mm #fecaca; }
.arr { color: #9ca3af; }
.mono td { font-family: Consolas, monospace; font-size: 8pt; padding: 1mm 1.6mm; }
.stat { display: flex; gap: 3mm; margin: 2mm 0; } .stat div { flex: 1; background: #f3f4f6; border-radius: 2mm; padding: 2mm; text-align: center; font-size: 8.5pt; color: #6b7280; } .stat b { display: block; font-size: 14pt; color: #111827; }
"""


def esc(s) -> str:
    return html.escape(str(s))


def uri(p: Path) -> str:
    return p.resolve().as_uri()


_page_no = [0]


def page(title: str, body: str, sub: str = "") -> str:
    _page_no[0] += 1
    return (f'<section class="page"><div class="bar"><span>{esc(title)}</span><small>{esc(sub)}</small></div>{body}'
            f'<div class="foot"><span>Multi-Agent Mixture of Experts · staff-level interview guide</span><span>{_page_no[0] + 1}</span></div></section>')


def fig_page(title: str, img: Path, one: list[str], why: list[str], ask: list[str], sub: str = "") -> str:
    li = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    body = (f'<img class="fig" style="max-height:136mm" src="{uri(img)}">'
            f'<div class="cols"><div class="col c1"><h4>What you are looking at</h4>{li(one)}</div>'
            f'<div class="col c2"><h4>Why it matters</h4>{li(why)}</div>'
            f'<div class="col c3"><h4>Interview angle</h4>{li(ask)}</div></div>')
    return page(title, body, sub)


def load_eval() -> dict | None:
    for n in ("eval_coco_detector.json", "eval_stress_detector.json", "eval_stress.json"):
        p = ROOT / "outputs" / n
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def venice_pages() -> list[str]:
    d = ROOT / "outputs" / "venice"
    if not d.exists():
        return []
    pages = []
    for ann in sorted(d.glob("*_annotated.png")):
        stem = ann.name[: -len("_annotated.png")]
        if stem == "venice":  # this photo already has its own step-by-step walkthrough
            continue
        rep = d / f"{stem}_report.json"
        rows = ""
        meta = ""
        if rep.exists():
            data = json.loads(rep.read_text(encoding="utf-8"))
            for r in data.get("regions", [])[:6]:
                attrs = r.get("attributes", {})
                cell = "<br>".join(f"<b>{esc(a)}</b>: {esc(v.get('value'))} <small>(conf {v.get('confidence', 0):.2f} · agree {v.get('agreement', 0):.2f}"
                                   f"{' · CONTESTED' if v.get('contested') else ''}{' · changed mind: ' + ', '.join(v['changed_their_mind']) if v.get('changed_their_mind') else ''})</small>"
                                   for a, v in attrs.items())
                rows += f"<tr><td class='k'>#{esc(r.get('id'))} {esc(r.get('label'))}</td><td>{cell}</td><td>{esc(r.get('caption', ''))}</td></tr>"
            m = data.get("metrics", {})
            meta = (f"<p><b>{m.get('messages_total', '?')}</b> agent messages · <b>{m.get('jobs_with_debate', '?')}</b> of {m.get('jobs', '?')} jobs went to debate · "
                    f"<b>{m.get('conversions', '?')}</b> minds changed · <b>{m.get('contested', '?')}</b> contested · wall <b>{m.get('wall_ms', '?')} ms</b></p>")
        body = (f'<div class="grid2"><div style="flex:1.15"><img class="thumb" style="max-height:150mm;object-fit:contain" src="{uri(ann)}"></div>'
                f'<div style="flex:1"><h3>What the pipeline answered</h3><table><tr><th>object</th><th>attributes (value · confidence · agreement)</th><th>VLM caption</th></tr>{rows}</table>{meta}'
                f'<div class="warn">Reference photo supplied by you (data/input_image_reference). No hand-made ground truth exists for it, so this page shows behaviour, not accuracy.</div></div></div>')
        pages.append(page(f"Worked example · {stem}", body, "YOLOX-tiny → router → debating experts"))
    return pages


STEPS = ["1 · Input frame", "2 · Detect", "3 · Select + crop", "4 · Route + answer", "5 · Debate", "6 · Decide + log"]


def strip(active: int) -> str:
    chips = [f'<div class="chip {"on" if i == active else ""}">{esc(s)}</div>' for i, s in enumerate(STEPS, 1)]
    return '<div class="strip">' + '<span class="arr">▶</span>'.join(chips) + "</div>"


def stats(items: list[tuple[str, str]]) -> str:
    return '<div class="stat">' + "".join(f"<div><b>{esc(v)}</b>{esc(k)}</div>" for k, v in items) + "</div>"


def transcript_table(report: dict, job: str, limit: int = 16, skip_bids: bool = False) -> str:
    rows = [t for t in report.get("transcript", []) if t.get("job") == job or f"{job}" in str(t.get("summary", ""))]
    hidden = ("REQUEST", "FEEDBACK") + (("BID", "CFP") if skip_bids else ())
    rows = [t for t in rows if t["perf"] not in hidden][:limit]
    if not rows:
        return ""
    body = "".join(f"<tr><td>{t['id']}</td><td>{esc(t['from'])} → {esc(t['to'])}</td><td><b>{esc(t['perf'])}</b></td><td>{esc(str(t['summary'])[:150])}</td></tr>" for t in rows)
    return f'<table class="mono"><tr><th>#</th><th>from → to</th><th>type</th><th>what was said (real log)</th></tr>{body}</table>'


def job_ms(stem: str, job: str) -> str:
    p = ROOT / "outputs" / "venice" / "logs" / f"{stem}_moe_usage.md"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"| {job} |"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) >= 8:
                    return cells[7]
    return "?"


def walkthrough_pages() -> list[str]:
    from PIL import Image

    W = DIAG / "walkthrough"
    rp = ROOT / "outputs" / "venice" / "venice_report.json"
    if not rp.exists() or not (W / "walk_01_input.png").exists():
        return []
    rep = json.loads(rp.read_text(encoding="utf-8"))
    det = json.loads((W / "walk_summary.json").read_text(encoding="utf-8"))["detector"]
    m = rep["metrics"]
    src = ROOT / "data" / "input_image_reference" / "venice.jpg"
    iw, ih = Image.open(src).size
    img = lambda p, h=118: f'<img class="thumb" style="max-height:{h}mm;object-fit:contain" src="{uri(p)}">'
    P = []
    P.append(page("Step 1 · The input frame", strip(1) + f"""<div class="grid2"><div style="flex:1.3">{img(W / "walk_01_input.png", 130)}</div><div>
        {stats([("pixels", f"{iw}×{ih}"), ("objects known", "0"), ("VLM calls so far", "0")])}
        <h3>What happens</h3><p>The app receives one BGR frame. In a phone app it comes from CameraX / AVFoundation; the <b>frame scheduler</b> keeps only the newest frame (queue of 1) so a slow stage can never build a backlog.</p>
        <p>The system knows nothing yet: no objects, no colours, no captions. This is the photo you supplied (<code>data/input_image_reference/venice.jpg</code>).</p>
        <div class="good"><b>Design rule:</b> the camera never waits for the pipeline. Latency matters more than completeness.</div></div></div>""", "worked example · your reference photo"))
    P.append(page("Step 2 · Detect objects (YOLOX-tiny, ONNX Runtime)", strip(2) + f"""<div class="grid2"><div style="flex:1.3">{img(W / "walk_02_detector_raw.png", 130)}</div><div>
        {stats([("detections ≥ 0.30", str(det["n"])), ("detector time", f"{det['ms']:.0f} ms"), ("classes", ", ".join(det["labels"]))])}
        <h3>What happens</h3><p>Resize to 416×416, feed raw BGR 0–255 to YOLOX-tiny (19 MB, Apache-2.0), decode the three stride grids (8 / 16 / 32), keep boxes above the confidence threshold, run per-class NMS, map back to image coordinates.</p>
        <p>The numbers on the boxes are the detector's confidence. Note the overlapping boxes: several people sit inside the big gondola box.</p>
        <div class="good"><b>Why a detector first:</b> it costs 20–40 ms; a VLM costs ~1 s <i>per crop</i>. The detector decides <i>where</i> to spend the expensive compute.</div>
        <div class="warn">Licence note: Ultralytics YOLOv5/8/11 are AGPL-3.0; YOLOX is Apache-2.0, which is why it is used here.</div></div></div>""", "figure: raw detector output"))
    regs = rep["regions"]
    rows = "".join(f"<tr><td class='k'>#{r['id']} {esc(r['label'])}</td><td>{int(r['bbox'][2] - r['bbox'][0])}×{int(r['bbox'][3] - r['bbox'][1])} px</td>"
                   f"<td>{100 * (r['bbox'][2] - r['bbox'][0]) * (r['bbox'][3] - r['bbox'][1]) / (iw * ih):.1f} %</td></tr>" for r in regs)
    P.append(page("Step 3 · Select the objects worth analysing, and crop them", strip(3) + f"""<div class="grid2"><div style="flex:1.3">{img(ROOT / "outputs" / "venice" / "venice_annotated.png", 130)}</div><div>
        {stats([("raw boxes", str(det["n"])), ("kept (top-N)", str(len(regs))), ("rule", "score × √area")])}
        <table><tr><th>region</th><th>crop size</th><th>of image</th></tr>{rows}</table>
        <h3>What happens</h3><p>Importance = detector score × √(box area / image area): large, confident objects first; tiny boxes (&lt; 0.2 % of the image) are dropped; at most <b>N = 4</b> are kept. The order matters: under a latency budget the <i>least</i> important object is cut first.</p>
        <div class="warn"><b>Look at #4:</b> a 73×48 px crop. A 256M-parameter VLM has too few pixels to be reliable on it (see step 6).</div></div></div>""", "figure: the regions the agents will see"))
    P.append(page("Step 4 · Route and answer — contract net, cheap path (job 1:color, the big gondola)", strip(4) + f"""
        <div class="grid2"><div style="flex:1.45">{transcript_table(rep, "1:color")}</div><div>
        {stats([("experts awarded", "2 of 4"), ("debate", "none"), ("time for this job", job_ms("venice", "1:color") + " ms")])}
        <h3>What happens</h3><p>The router broadcasts a call for proposals (<b>CFP</b>). Every expert <b>BID</b>s with its competence and expected cost (pixel: 0.85, ~5 ms; VLM: 0.70, ~600 ms; geometry: 0 for colour). The gate score = competence ÷ (1 + 0.3 × cost) picks the top-2 and sends <b>AWARD</b>s.</p>
        <p>Each awarded agent answers <b>independently</b> (<b>INFORM</b>, no peeking). Here pixel and <code>vlm_fast</code> both said <b>black</b> → agreement ≥ 0.6 and confidence ≥ 0.45 → the moderator decides immediately: the <b>cheap path</b>, no debate.</p>
        <div class="good"><b>Why it matters:</b> most jobs end here. Debate is the exception, not the rule.</div></div></div>""", "real message log"))
    rounds = next((r["attributes"]["color"]["debate_rounds"] for r in regs if r["id"] == 4), "?")
    P.append(page("Step 5 · Debate — agents talk to each other (job 4:color, the small ferry)", strip(5) + f"""
        <div class="grid2"><div style="flex:1.45">{transcript_table(rep, "4:color", 20, skip_bids=True)}</div><div>
        {stats([("debate rounds", str(rounds)), ("extra agent (juror)", "vlm_alt"), ("job time", job_ms("venice", "4:color") + " ms")])}
        <h3>What happens</h3><p>Opening claims disagreed, so the moderator sent <b>DEBATE</b>: each agent judges the candidate answers with <i>its own</i> knowledge and sends a <b>STANCE</b> directly to its peers; then each answers <b>HOLD</b> or <b>CONCEDE</b> (<b>POSITION</b>). The pixel agent conceded.</p>
        <p>Still split after round 2 → one more agent (<code>vlm_alt</code>) was brought in as a <b>juror</b> for a final round. Result: <b>white</b>, agreement 1.00.</p>
        <div class="warn"><b>Cost of a debate:</b> this single job took about twice as long as the cheap-path job in step 4 and generated most of the extra messages.</div></div></div>""", "real message log"))
    cap_rows = ""
    for r in regs:
        c = r["attributes"].get("color", {})
        cap_rows += f"<tr><td class='k'>#{r['id']} {esc(r['label'])}</td><td>{esc(c.get('value'))} <small>(conf {c.get('confidence', 0):.2f}, rounds {c.get('debate_rounds')})</small></td><td>{esc(r['attributes'].get('position', {}).get('value'))}</td><td>{esc(r.get('caption', ''))[:110]}</td></tr>"
    P.append(page("Step 6a · Decide — what the system answered for every object", strip(6) + f"""<img class="fig" style="max-height:78mm;width:auto" src="{uri(W / "walk_03_crops_answers.png")}">
        <table><tr><th>object</th><th>colour (final)</th><th>position</th><th>caption chosen by the critic</th></tr>{cap_rows}</table>
        <div class="warn"><b>Read it critically (by eye, no ground truth):</b> #4 is a small <i>ferry boat</i>, not a bus — the critic chose <code>vlm_fast</code>'s confident but wrong caption (score 0.36) over <code>vlm_alt</code>'s correct <i>“A boat with a flag on the front”</i> (0.26). A caption that contradicts the detector class (bus ≠ boat) should be rejected.</div>""", "final answers"))
    allruns = ""
    for stem, lab in (("Venice-2023-Rialto-Bridge-001109-Hybris", "Rialto photo"), ("venice-canals-italy-free-photo", "canal photo"), ("venice", "gondola photo (walked through)")):
        p = ROOT / "outputs" / "venice" / f"{stem}_report.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            mm = d["metrics"]
            allruns += (f"<tr><td class='k'>{lab}</td><td>{len(d['regions'])}</td><td>{mm['messages_total']}</td><td>{mm['jobs_with_debate']} / {mm['jobs']}</td><td>{mm['conversions']}</td>"
                        f"<td>{mm['wall_ms'] / 1000:.1f} s</td><td>{mm['cpu_ms'] / mm['wall_ms']:.1f}</td><td>{mm['rss_mb']:.0f} MB</td></tr>")
    P.append(page("Step 6b · Log — the metrics of the run", strip(6) + f"""<img class="fig" style="max-height:74mm;width:auto" src="{uri(W / "walk_04_metrics.png")}">
        <table><tr><th>your reference photo</th><th>objects</th><th>messages</th><th>jobs debated</th><th>minds changed</th><th>wall</th><th>cores busy</th><th>RSS</th></tr>{allruns}</table>
        <p style="font-size:9pt">Compute was <b>~100 % VLM</b> (pixel and geometry cost ≈ 0 ms). <b>~4 cores</b> were busy: acceptable on a laptop, a battery and heat problem on a phone. RSS dropped <b>1981 → 1201 MB</b> after loading the identical VLM weights once instead of once per agent (same answers, same latency).</p>""", "metrics · all three photos"))
    return P


def system_design_pages() -> list[str]:
    P = []
    P.append(page("System design problem — statement, requirements, constraints", """
      <div class="good"><b>Design:</b> a phone app that looks through the camera, finds objects and describes them (colour, position, caption) <b>entirely on-device</b>, using a vision-language model and cooperating agents.</div>
      <div class="grid2"><div><h3>Clarify first</h3><table><tr><th>Ask</th><th>Why</th></tr>
      <tr><td>Live video or stills?</td><td>budget per frame vs per request</td></tr><tr><td>Offline / privacy?</td><td>rules out a cloud VLM by default</td></tr>
      <tr><td>What does “describe” mean?</td><td>fixed attributes are cheap and checkable</td></tr><tr><td>Latency of a tap?</td><td>defines the tiers</td></tr>
      <tr><td>Which phones?</td><td>RAM, NPU, execution provider</td></tr><tr><td>Cost of a wrong answer?</td><td>decides if uncertainty is shown</td></tr></table></div>
      <div><h3>Targets (ASSUMED until measured on a phone)</h3><table><tr><th>Requirement</th><th>Target</th></tr>
      <tr><td>First useful answer (p95)</td><td>&lt; 3 s</td></tr><tr><td>App peak memory</td><td>≲ 1 GB</td></tr><tr><td>Sustained use</td><td>no thermal throttling in 5 min</td></tr>
      <tr><td>Battery</td><td>≤ ~5 % per 10 min of use</td></tr><tr><td>Privacy</td><td>no image leaves the device</td></tr><tr><td>Failure</td><td>degrade, never crash (OOM, low battery)</td></tr></table></div></div>
      <div class="warn"><b>Discipline:</b> every number in this section is tagged <b>MEASURED</b> (laptop x86 CPU), <b>DERIVED</b> (arithmetic on measured parts) or <b>ASSUMED</b> (must be measured on a phone).</div>""", "system design interview"))
    P.append(fig_page("System design — the architecture", DIAG / "fig10_phone_app_architecture.png",
        ["Everything inside the green box runs on the phone, offline. UI → frame scheduler → perception → agent runtime, all served by one model manager.",
         "Platform signals (thermal, battery, memory) lower the Deadline budget, fps and k. The backend is optional and never sees an image.",
         "Three tiers at the bottom are the main design decision."],
        ["Separation of the expensive part (VLM, ≈ 1 s per crop) from the cheap part (detector, 20–40 ms).",
         "Memory is the scarce resource: identical weights are loaded once (RSS 1981 → 1201 MB).",
         "Everything is observable: usage log, SLO counters, transcripts."],
        ["“Why three tiers?” (do not pay for a debate when a detector is enough).",
         "“What runs when the phone is hot?” (Deadline, k, fps; DEEP only when charging).",
         "“How do you ship a 486 MB model?” (versioned bundles, delta updates, checksums)."], "system design · figure 10 (also draw.io page 8)"))
    P.append(fig_page("System design — capacity maths", DIAG / "fig11_capacity.png",
        ["A: model bundle ≈ 486 MB on disk; RAM 1981 MB with two model copies, 1201 MB with shared weights. B: latency per tier. C: your three Venice photos in the DEEP tier.",
         "DEEP used ≈ 4 cores for the whole run."],
        ["Vision encoder = 357 of 486 MB and 0.6–1.1 s per crop: it dominates both memory and time.",
         "Int8 / fp16 vision encoders exist but did not run on the CPU provider: open item.",
         "Phone numbers are ASSUMED (2–4× slower): so TAP and DEEP must be asynchronous with a progressive UI."],
        ["“What is your first measurement on a real phone?” (peak RSS, cold start, TAP p95, thermal).",
         "“Why not quantise everything?” (op support; accuracy check).",
         "“Is 4 cores acceptable?” (not continuously: on demand or charging)."], "system design · figure 11"))
    P.append(page("System design — the three tiers and the deep dives", """
      <table><tr><th>Tier</th><th>Trigger</th><th>Pipeline</th><th>Cost (laptop)</th></tr>
      <tr><td class="k">LIVE</td><td>continuous</td><td>detector + tracker + cache</td><td>20–40 ms / frame (measured)</td></tr>
      <tr><td class="k">TAP</td><td>user taps an object</td><td>one VLM agent + geometry agent</td><td>≈ 1.0–1.5 s / object (derived)</td></tr>
      <tr><td class="k">DEEP</td><td>Analyze, or charging + idle</td><td>full mixture + peer debate, ≤ 4 objects</td><td>≈ 3.4–4.4 s / object, ≈ 4 cores (measured)</td></tr></table>
      <div class="warn"><b>Why not debate by default?</b> On real COCO images (N = 59, boxes from the detector): best single VLM 0.93, all-3 vote 0.97 (not significant), sparse top-2 + debate 0.63, top-2 vote-only 0.75. On the earlier stress set debate only tied voting. Debate adds an <i>explanation, an agreement score and a CONTESTED flag</i>, not accuracy: worth paying for on demand, and only after the gate is fixed.</div>
      <div class="cols"><div class="col c1"><h4>Scheduling</h4><ul><li>newest frame wins; camera never blocks</li><li>Deadline: router awards only experts that fit; debate skipped &lt; 400 ms left → flag “degraded”, not cached</li><li>report p50 / p95 / max, drops, SLO misses</li></ul></div>
      <div class="col c2"><h4>Memory</h4><ul><li>share identical weights (−39 %)</li><li>vision encoder next (357 MB)</li><li>lazy load; unload on pressure</li><li>cap crops per frame</li></ul></div>
      <div class="col c3"><h4>Power / thermal</h4><ul><li>burst of ≈ 4 cores is the issue</li><li>lower k, budget, fps when hot</li><li>DEEP when charging</li><li>not measured yet</li></ul></div>
      <div class="col c4"><h4>Delivery / testing</h4><ul><li>versioned bundles, remote config, canary</li><li>shadow-mode DEEP vs TAP</li><li>device-farm soak, fault injection</li></ul></div></div>""", "tiers · deep dives"))
    P.append(page("System design — what I measured, derived, assumed, and the measurement plan", """
      <div class="grid2"><div><table><tr><th>Claim</th><th>Status</th></tr>
      <tr><td>Disk 486 MB · RSS 1981 → 1201 MB · detector 20–40 ms · vision 0.6–1.1 s · DEEP 3.4–4.4 s/object · ≈ 4 cores</td><td><b style="color:#059669">MEASURED</b> (x86 laptop, Python)</td></tr>
      <tr><td>TAP ≈ 1.0–1.5 s</td><td><b style="color:#d97706">DERIVED</b> from measured parts</td></tr>
      <tr><td>Phone 2–4× slower · 1 GB budget · 3 s SLO · ≤ 5 % battery / 10 min</td><td><b style="color:#dc2626">ASSUMED</b></td></tr>
      <tr><td>ORT-mobile footprint · NNAPI / CoreML speed-up · thermal and power</td><td><b style="color:#6b7280">UNKNOWN</b></td></tr>
      <tr><td>Debate improves accuracy</td><td><b style="color:#dc2626">NOT SUPPORTED</b>: real COCO N = 59: debate mixture 0.63 vs best VLM 0.93 (p &lt; 0.001); vs vote-only 8 lost / 1 gained (p = 0.04)</td></tr></table></div>
      <div><h3>First week on a real phone</h3><ol style="margin:0;padding-left:5mm;line-height:1.5"><li>Build ORT-mobile; run the same three model files; record cold start, TAP p50 / p95, peak RSS.</li><li>Compare XNNPACK vs NNAPI / CoreML; record energy with OS battery stats or a power monitor.</li><li>5-minute soak: LIVE + five TAPs; log thermal status and fps.</li><li>Replace every ASSUMED value with a measured one and re-decide the tiers.</li></ol>
      <h3>35-minute answer</h3><p style="font-size:9.5pt">0–3 clarify · 3–6 requirements and SLOs · 6–12 capacity maths · 12–20 architecture and tiers · 20–30 two deep dives (memory; failure modes with the Venice evidence) · 30–35 trade-offs, measurement plan, what is assumed.</p></div></div>
      <div class="warn"><b>Do not say:</b> “production-ready on ARM”, “debate improves accuracy”, or any phone number without the word <i>assumed</i>.</div>""", "honesty table"))
    return P


def realdata_pages() -> list[str]:
    fig, audit = DIAG / "fig12_real_data_result.png", DIAG / "coco_sample_audit.png"
    P = []
    if fig.exists():
        P.append(page("Real open-source data: what happened when the system met COCO images", f'<img class="fig" style="max-height:118mm" src="{uri(fig)}">'
            """<div class="cols"><div class="col c1"><h4>What was done</h4><ul><li>59 real COCO val2017 objects (vehicles), one per image, crop boxes from the real YOLOX detector (recall 0.98)</li><li>colour label = what ≥ 2 human captions say; mixed-colour objects dropped</li></ul></div>
            <div class="col c4"><h4>What it showed</h4><ul><li>Both VLMs ≈ 0.93; the pixel agent only 0.42 (it sees sky and road)</li><li>The gate still gave it prior 0.85, so top-2 mixtures fall to 0.63–0.75</li><li>Debate worse than vote-only (8 lost / 1 gained, p = 0.04)</li></ul></div>
            <div class="col c3"><h4>Interview angle</h4><ul><li>Synthetic and hand-picked crops hid this: always evaluate on data you did not choose</li><li>Fix to try next (on a separate split): learn expert trust from labels per scene type, or crop to the object mask</li></ul></div></div>""", "N = 59 · COCO val2017 · exact McNemar"))
    if audit.exists():
        P.append(page("The labels, audited by eye (30 of the 59 objects)", f'<img class="fig" style="max-height:132mm" src="{uri(audit)}">'
            """<div class="warn"><b>Silver standard, not gold:</b> colour comes from human captions, not per-object annotation. Most labels look right (red biplane, blue bus, green motorcycle, orange train, yellow school bus); some are arguable
            (a dark-navy truck labelled blue, a grey car labelled silver). Label noise is not measured here, so treat accuracy differences of one or two items as noise. Data: COCO annotations CC BY 4.0; images are Flickr images with their own licences: kept outside the repository.</div>""", "dataset audit"))
    return P


def amba_pages() -> list[str]:
    P = []
    big = next(iter(sorted((DIAG / "drawio").glob("09_*.png"))), None)
    if big is not None:
        P.append(page("Hardware deployment on an Amba CV board (Python runtime + ONNX → flexibin)", f'<img class="fig" style="max-height:176mm" src="{uri(big)}">',
                      "amba/ folder · page 9 of the draw.io file"))
    for pat, title, sub in (("11_*.png", "Severity-aware decisions: latency vs severity", "page 11 of the draw.io file"),
                            ("12_*.png", "KV-cache layout finding: right-padded vs left-padded", "page 12 of the draw.io file")):
        img = next(iter(sorted((DIAG / "drawio").glob(pat))), None)
        if img is not None:
            P.append(page(title, f'<img class="fig" style="max-height:176mm" src="{uri(img)}">', sub))
    P.append(page("Amba deployment — what was built, what was measured, what is unverified", """
      <div class="grid2"><div><h3>Built (amba/)</h3><table><tr><th>Piece</th><th>Role</th></tr>
      <tr><td class="k">config/amba_vlm.yaml</td><td>SDK path, binding names, flexibin paths, geometry, dtypes, kv_layout: everything board-specific, nothing stored from the SDK</td></tr>
      <tr><td class="k">amba_vlm/sdk.py</td><td>dynamic import of the SDK Python binding, config-driven calls, CMA buffer → numpy views</td></tr>
      <tr><td class="k">amba_vlm/pipeline.py</td><td>VLMAmbaFwk: init → vision → token-by-token prefill → greedy decode (C++ names kept as aliases)</td></tr>
      <tr><td class="k">amba_vlm/severity.py</td><td>severity → action, token budget from a latency model</td></tr>
      <tr><td class="k">onnx_to_flexibin.sh</td><td>one file: freeze shapes, calibration bins, Makefile.in per model, remoteconfig + make cvb, collect (<b>not run</b>)</td></tr>
      <tr><td class="k">tests (23)</td><td>fake backends, fake SDK binding, real-model parity</td></tr></table></div>
      <div><h3>Measured on the PC (ONNX Runtime emulator)</h3><div class="stat"><div><b>'red.' = 'red.'</b>emulated pipeline vs reference VLM</div><div><b>exact</b>prompt ids vs Hugging Face processor</div></div>
      <div class="warn"><b>Finding:</b> the ONNX decoder writes the new key at index sum(mask) − 1, so its KV cache is <b>right-padded</b>. A left-padded slide (as in the C++ UpdateKv) misplaces tokens (logits off by 13–27). Verify on the board by dumping present.0.key after step 0.</div>
      <h3>Derived</h3><p>60 KV tensors = 11.8 MB per decoder step; an 86-token prompt moves ≈ 1 GB in and 1 GB out of DRAM.</p>
      <h3>Unverified (needs the SDK)</h3><p>the Python binding names · vision-encoder NonZero · int64 → int32 casts · 63 / 61 IO tensors · dotted tensor names · board latency (severity numbers are placeholders).</p>
      <div class="good">Separate guide: <b>amba/docs/ONNX_to_Flexibin_Guide.pdf</b> (Makefile.in basics, data formats, large-VLM specifics, checklist).</div></div></div>""", "built · measured · unverified"))
    return P


def skills_page() -> list[str]:
    card = DIAG / "skills_card.png"
    if not card.exists():
        return []
    return [page("One-image skill card (resume / portfolio)", f'<img class="fig" style="max-height:176mm" src="{uri(card)}">', "docs/diagrams/skills_card.png")]


def build() -> str:
    ev = load_eval()
    kp = ""
    if ev:
        r = ev["results"]
        det = ev.get("detector") or {}
        g = lambda k: f"{r[k]['accuracy']:.2f}" if k in r else "–"
        kp = ('<div class="cols" style="margin-top:3mm">'
              f'<div class="kpi"><div class="big">{g("vlm_fast only")}</div><small>best single VLM · real COCO, N = 59</small></div>'
              f'<div class="kpi"><div class="big">{g("MoE top-2 INPUT-AWARE, vote only")}</div><small>sparse top-2, vote only</small></div>'
              f'<div class="kpi"><div class="big">{g("MoE top-2 INPUT-AWARE gate")}</div><small>sparse top-2 + peer debate (worse!)</small></div>'
              f'<div class="kpi"><div class="big">{ev["diversity"]["oracle_accuracy_any_expert_right"]:.2f}</div><small>oracle: any expert right</small></div>'
              f'<div class="kpi"><div class="big">{det.get("detector_recall", "–")}</div><small>YOLOX detector recall on the real objects</small></div></div>')
    P = []
    # ---- cover
    _page_no[0] += 1
    P.append(f"""<section class="page cover"><span class="pill">Multi-agent agentic VLM vision app</span><span class="pill">On-device · phone / tiny device</span><span class="pill">Staff-level interview guide</span>
      <h1>Agentic VLM Vision on a Tiny Device<br>Multi-Agent Mixture of Experts</h1><h2>Built, benchmarked and honestly evaluated: a detector, a router and debating SmolVLM agents that run on a CPU under a latency budget.</h2>
      <p style="font-size:13pt;line-height:1.5;max-width:235mm;border-left:2mm solid #5eead4;padding-left:5mm"><b>One-line headline:</b> Built and benchmarked an on-device multi-agent VLM vision pipeline
      (YOLOX → sparse router → debating SmolVLM experts → decision with uncertainty) that runs on CPU under a latency budget, cut RAM by 39 % by sharing weights, and shows with measurements when the debate helps and when it does not.</p>
      <p style="font-size:11.5pt;line-height:1.55;max-width:235mm">YOLOX-tiny detector → router (sparse MoE) → SmolVLM-256M agents + pixel + geometry agents → peer-to-peer debate → moderator → decision with agreement,
      dissent and a CONTESTED flag. Python + ONNX Runtime, real-time budget, usage log. Every number was measured on one laptop CPU (i7-11850H); phone numbers are marked ASSUMED.</p>
      <p style="margin-top:8mm;font-size:10pt;opacity:.85">Contents: pitch · concept map · whole project on one page · complete block diagram · step-by-step walkthrough on your Venice photo (input → detect → select → route → debate → decide + metrics) · architecture · debate sequence · decision flow · gate · belief maths · results · diversity &amp; calibration · real-time · edge measurements · system design for a phone app · Amba hardware deployment · severity policy · KV-cache layout · limitations · how to run · interview cheat sheet · skill card</p></section>""")
    # ---- pitch
    P.append(page("The 60-second pitch and the numbers behind it", f"""
      <div class="good"><b>Say this:</b> “I built a sparse mixture of independent agents that debate by exchanging beliefs. A router decides which experts are worth their cost, a moderator returns an answer
      <i>plus</i> how much the agents agreed, and a real-time layer degrades gracefully under a deadline. I measured when it helps and when it does not.”</div>
      {kp}
      <h3>What the measurements say (be able to explain each)</h3>
      <div class="cols"><div class="col c1"><h4>It works because</h4><ul><li>Errors of the pixel agent and the VLMs barely overlap → oracle 1.00</li><li>The gate drops the pixel agent in the dark (quality score)</li><li>Debate explains <i>why</i> an answer was chosen (transcript)</li></ul></div>
      <div class="col c4"><h4>It does not help when</h4><ul><li>The gate trusts a weak expert: the pixel agent is 0.42 on real COCO objects (background pixels), yet its prior was 0.85</li><li>The two VLMs share weights → correlated errors; the best single VLM is already 0.93</li><li>Real data: debate 0.63 &lt; vote-only 0.75 &lt; best single VLM 0.93</li></ul></div>
      <div class="col c2"><h4>Honest caveats</h4><ul><li>N = 59 real COCO objects, colour label from human captions (silver standard, some noise) → ±6 points</li><li>The earlier N = 42 stress set had hand-drawn boxes: its mixture results did not transfer</li><li>2-CPU run is an emulation, not an ARM/NPU board</li></ul></div></div>
      <div class="warn"><b>A bug I found by distrusting a surprising result:</b> a cache keyed on Python <code>id(image)</code> let a new frame inherit the previous frame's image-quality score (ids are recycled). Debate scored 0.79 until I replayed one item in isolation, saw it disagree with the batch, found the leak and fixed it (0.88).</div>""", "pitch + evidence"))
    # ---- concept map
    P.append(page("Concept map — where this project sits", """
      <table><tr><th>Approach</th><th>Who combines the answers</th><th>Gate learned?</th><th>Do experts talk?</th><th>Cost</th><th>Main risk</th></tr>
      <tr><td class="k">Ensemble / vote</td><td>vote or average of outputs</td><td>no gate (all run)</td><td>no</td><td>N × model</td><td>correlated errors: N copies ≈ 1 voter</td></tr>
      <tr><td class="k">Classic MoE (Jacobs 1991)</td><td>gating network weights experts per input</td><td>yes, trained jointly</td><td>no</td><td>all or top-k</td><td>needs joint training data</td></tr>
      <tr><td class="k">Sparse neural MoE (Shazeer 2017, Mixtral)</td><td>learned router inside a layer</td><td>yes + load-balancing loss</td><td>no (same network)</td><td>top-k of many</td><td>expert collapse · needs training</td></tr>
      <tr><td class="k">Mixture-of-Agents (2024)</td><td>an aggregator LLM synthesises proposals</td><td>no (fixed layers)</td><td>no (read by the aggregator)</td><td>layers × LLM calls</td><td>aggregator inherits proposers' bias</td></tr>
      <tr><td class="k">Multi-agent debate (Du 2023)</td><td>agents revise after seeing each other</td><td>no</td><td>YES, rounds</td><td>rounds × agents</td><td>sycophancy · herding · no gain over voting</td></tr>
      <tr class="me"><td class="k">THIS PROJECT</td><td>peer-to-peer debate + moderator, geometric belief pooling</td><td>hand-built, input-aware, online trust</td><td>YES: STANCE messages</td><td>cheap path first, budgeted</td><td>over-confident agent wins · tiny N</td></tr></table>
      <div class="cols" style="margin-top:4mm"><div class="col c1"><h4>Conditional computation</h4><p>Pay only for experts worth their cost for <i>this</i> input. Same idea as Mixtral, different mechanism: no learned router weights, no load-balancing loss; experts are separate models.</p></div>
      <div class="col c2"><h4>Why diversity matters</h4><p>Condorcet: majority voting improves only if voters are independent. Diversity ranking: different modality &gt; different model &gt; different crop &gt; different prompt. My two VLMs are the weakest kind.</p></div>
      <div class="col c3"><h4>Say it honestly</h4><p>“It is a system-level mixture with a hand-built gate, not a trained neural MoE.” Citations are from memory: verify before quoting (Jacobs 1991, Shazeer 2017, Du 2023, Wang 2024).</p></div></div>""", "mixture of experts vs the alternatives"))
    # ---- complete block (draw.io export)
    big = DIAG / "drawio" / "01_1_complete_block_diagram.png"
    whole = next(iter(sorted((DIAG / "drawio").glob("10_*.png"))), None)
    if whole is not None:
        P.append(page("The whole project on one page (real data → agents → Amba board)", f'<img class="fig" style="max-height:176mm" src="{uri(whole)}">', "page 10 of the draw.io file"))
    if big.exists():
        P.append(page("The complete block diagram (editable: blockgram_multiagent.drawio)", f'<img class="fig" style="max-height:176mm" src="{uri(big)}">', "page 1 of the draw.io file · 12 pages in total"))
    P.extend(walkthrough_pages())
    F = lambda n: DIAG / n
    P.append(fig_page("Architecture — image to decision", F("fig01_architecture.png"),
        ["Top row: detector finds objects, the region selector keeps the most important ones, the coordinator makes one job per object × question.",
         "Middle: the router awards experts; experts exchange STANCE messages directly (red); the moderator reads claims and positions.",
         "Bottom: critic, report, usage log; infrastructure strip: blackboard, bus, deadline, reliability."],
        ["Separation of concerns: perception, routing, expertise, arbitration, observability are separate modules.",
         "Every arrow is a message that is logged → the whole run can be replayed and audited.",
         "The detector is a real YOLOX-tiny model (Apache-2.0, ≈ 20 ms), not a hand-drawn box."],
        ["“Where would you put the cache, and why?” (before the mixture: it is the expensive part).",
         "“What is the unit of work?” (job = region × aspect).",
         "“How do you add a fifth expert?” (implement 4 methods; the router finds it via bids)."], "figure 1"))
    P.append(fig_page("One real debate, message by message", F("fig02_debate_sequence.png"),
        ["The red car: pixel agent says blue (pixel share red 24 % vs blue 28 %), vlm_fast says red.",
         "No consensus → the moderator opens the floor; each agent judges the candidates with its own knowledge and sends a STANCE to the other.",
         "pixel concedes (0.57), vlm_fast holds (0.80) → decision red, agreement 1.00."],
        ["Agents change their minds because of <i>evidence they can evaluate</i>, not because the moderator said so.",
         "17 messages for one answer: this is the cost of debate — hence the cheap path first.",
         "The transcript is the explanation: who said what, who converted."],
        ["“How do you stop herding?” (independent opening claims; new evidence in later rounds).",
         "“What if the pixel agent had been confident and wrong?” (see belief-revision figure).",
         "“What terminates the debate?” (round cap, juror, contested flag)."], "figure 2 · real run"))
    P.append(fig_page("The moderator's decision flow", F("fig03_moderator_flow.png"),
        ["Cheap path first: enough agreement and confidence → decide with no debate.",
         "Not enough time → decide and flag <i>degraded</i>. Otherwise round 1, then a second look with new evidence, then one juror.",
         "Still split → pool beliefs; margin &lt; 0.25 → flag CONTESTED."],
        ["Bounded rounds guarantee termination and bounded latency.",
         "The output is never just a label: agreement, dissent, rounds, contested, degraded.",
         "‘I am not sure’ is a feature: downstream code can route contested items to a human."],
        ["“Why 0.6 and 0.45?” (two equal experts 2-vs-1 give 0.67; tuned on 12 clean items — a limitation).",
         "“Would you use more rounds?” (only with new evidence per round).",
         "“What goes in the SLO?” (p95 latency, degraded rate)."], "figure 3"))
    P.append(fig_page("The gate — who gets to answer", F("fig04_gating.png"),
        ["score = competence ÷ (1 + λ · cost). Left: a well-lit scene → cheap pixel agent + one VLM. Right: a dark scene → the pixel agent lowers its own bid, both VLMs answer.",
         "Black outline = selected (top-2).",
         "Numbers: VLM prior cost 600 ms, λ = 0.3, pixel 5 ms."],
        ["Input-aware gating is where a mixture earns its keep: an expert's competence depends on the input.",
         "Static gate scored lower than input-aware in the stress set (see results).",
         "The sparsity saving is small when only 1–2 experts are competent for a question (measured active fraction 0.94)."],
        ["“How is this different from Mixtral's router?” (hand-built vs learned; no load-balance loss).",
         "“How would you learn the gate?” (contextual bandit / classifier on image-quality, box size, label).",
         "“Can the router be gamed by an agent bidding high?” (trust from outcomes)."], "figure 4"))
    P.append(fig_page("Belief revision — and the failure mode", F("fig05_belief_revision.png"),
        ["Left: the real red-car debate recomputed with the project's own function: pixel moves 0.46 → 0.58 and concedes, vlm_fast stays at 0.80.",
         "Right: how my own posterior on the right answer falls as a peer becomes more confident in a wrong answer — below the dashed line the <b>correct agent concedes</b>.",
         "σ = stubbornness (0.2 / 0.5 / 0.8)."],
        ["Geometric pooling treats beliefs as independent evidence: a confident ‘no’ acts like a veto.",
         "That independence assumption breaks when agents share a failure mode.",
         "Confidence-driven concession is only as safe as calibration."],
        ["“What is the failure mode of this protocol?” — over-confident wrong peer. Detect: reliability diagram/ECE, audit concessions to wrong peers, inject a scripted confident-wrong agent.",
         "“Fix?” — temperature scaling per agent, cap peer influence, require new evidence, learn trust from ground truth, not from agreement."], "figure 5"))
    P.append(fig_page("Measured results — accuracy vs cost", F("fig06_results.png"),
        ["Each dot is a configuration; x = mean compute per object, y = accuracy. Bars: accuracy per condition (clean, dark, fog, blur, and two held-out levels).",
         "Boxes come from the real detector (end-to-end); a miss would count as wrong.",
         "Vote-only and debate tie; the best single VLM is as accurate and ~2× cheaper."],
        ["Isolating each ingredient (single → dense → top-k → input-aware → vote-only vs debate) is how you show what the machinery adds.",
         "Here debate did not beat voting: its value is the explanation and the contested flag, not accuracy.",
         "Held-out conditions (dark_h, fog_h) were not used to set thresholds; the mild-fog case was not detected by the quality heuristic."],
        ["“1–2 items differ — is that real?” (No: ±8 points at N = 42; use paired McNemar and more data).",
         "“What would you do with a week?” (200+ labelled crops, intervals, calibration, ablation of the quality score)."], "figure 6"))
    P.append(fig_page("Why a mixture can help — error diversity and calibration", F("fig07_diversity_calibration.png"),
        ["Left: how many of the 42 items each expert gets wrong, and how often experts fail together. Oracle = any expert right.",
         "Right: average confidence when right vs when wrong. A big gap means the confidence is usable for deciding who concedes.",
         "The pixel agent's gap is about zero → its confidence says nothing."],
        ["Oracle is the ceiling of any combiner; if the best single expert is already close, there is little to gain.",
         "Calibration decides whether concessions are safe (see figure 5).",
         "VLM–VLM error overlap is the weak-diversity evidence (same weights)."],
        ["“How would you measure error correlation?” (pairwise joint-error matrix, Cohen's kappa).",
         "“ECE?” (bucket by confidence, compare accuracy; beware bin choice and small N)."], "figure 7"))
    P.append(fig_page("Real-time on a tiny device", F("fig08_realtime.png"),
        ["Camera never blocks; a size-1 queue drops older frames (newest wins). A worker runs detector → temporal cache → agents only on cache misses, under a deadline.",
         "Bottom bar: where one crop's time goes — the vision encoder is ≈ 90 %."],
        ["Latency matters more than completeness: dropped frames are counted and reported.",
         "Degraded answers are not cached, so the next frame retries (progressive completion).",
         "Stills with noise are the best case for the cache: measure on real footage."],
        ["“p95 vs mean?” (deadline misses hide in the tail).",
         "“What do you cut first when the board is 5× slower?” (crops, then cache TTL, then debate).",
         "“What is not tested?” (real ARM/NPU, thermal throttling, real video)."], "figure 8"))
    P.append(fig_page("Edge measurements — threads and quantisation", F("fig09_edge_measurements.png"),
        ["A: more threads are faster but burn disproportionately more CPU (36 % parallel efficiency at 8).",
         "B: q4 decoder + int8 embed = 11.7 ms/token vs 41.4 fp32; bnb4 was slower than fp32 on CPU.",
         "C: cold start 2.1 s vs 11.7 s."],
        ["‘Smaller’ is not ‘faster’: it depends on kernels the runtime actually has.",
         "int8/fp16 vision encoders do not run on the CPU provider (ConvInteger unsupported) → vision stays fp32.",
         "On a shared device, fewer threads leave room for other work."],
        ["“Why not quantise the vision encoder?” (provider lacks the op; next step: QDQ format / another EP).",
         "“How do you port to an Ambarella / ARM NPU?” (export, calibrate, per-layer accuracy check, vendor toolchain)."], "figure 9"))
    P.extend(realdata_pages())
    P.extend(system_design_pages())
    P.extend(amba_pages())
    P.extend(venice_pages())
    # ---- limitations
    P.append(page("Limitations, bottlenecks and conditions — say them first", """
      <table><tr><th>Area</th><th>Limitation / bottleneck</th><th>Evidence</th><th>What I would do next</th></tr>
      <tr><td class="k">Evaluation</td><td>N = 59 real COCO objects; colour label derived from human captions (silver standard); synthetic items inflated the pixel agent earlier</td><td>±6 points; exact McNemar used; label noise unmeasured</td><td>200+ objects with direct colour labels, audit the labels</td></tr>
      <tr><td class="k">Detector</td><td>Recall 1.0 is optimistic: I drew boxes around objects it finds</td><td>mean IoU 0.85</td><td>label independently; report mAP / per-class recall</td></tr>
      <tr><td class="k">Diversity</td><td>Two VLM experts share weights and quantisation</td><td>both-VLMs-wrong overlap</td><td>add a different model family (e.g. CLIP zero-shot colour)</td></tr>
      <tr><td class="k">Calibration</td><td>Concession is confidence-driven; pixel confidence is uninformative</td><td>0.75 right vs 0.72 wrong</td><td>per-agent temperature scaling, reliability diagrams</td></tr>
      <tr><td class="k">Quality heuristic</td><td>Mild fog is not detected (held-out)</td><td>fog_h quality 1.00</td><td>learned quality score, more conditions</td></tr>
      <tr><td class="k">Compute</td><td>Vision encoder 0.6–1.1 s per crop dominates; top-2 saves little</td><td>active fraction 0.94</td><td>cache, crop cap, smaller vision tower, NPU</td></tr>
      <tr><td class="k">Gate learning</td><td>Reliability learns from <i>agreement</i> (circular)</td><td>design choice</td><td>delayed ground truth / human audits</td></tr>
      <tr><td class="k">Hardware</td><td>2-CPU pinning ≠ ARM/NPU; frequency, cache, memory differ</td><td>emulation only</td><td>run on the real board, measure thermals</td></tr>
      <tr><td class="k">Licensing</td><td>YOLOX Apache-2.0 is safe; Ultralytics YOLOv5/8/11 are AGPL-3.0</td><td>—</td><td>check licences before shipping</td></tr></table>""", "bottlenecks · conditions · next steps"))
    # ---- how to run
    P.append(page("How to run it (step by step)", """
      <div class="grid2"><div><h3>1 · One-time setup (Marigold environment)</h3>
      <pre>conda activate Marigold
cd D:\\innovation\\FDE_agenticVLM
python scripts\\fetch_detector.py        # YOLOX-tiny / -s (Apache-2.0)
cd multi_agent_moe
python -m mamoe doctor                  # checks packages + model files</pre>
      <h3>2 · Run on an image (detector chooses the objects)</h3>
      <pre>python -m mamoe run --image data\\input_image_reference\\venice.jpg ^
     --labels boat,person --max-regions 4 --aspects color,position ^
     --threads 4 --show-transcript</pre>
      <h3>3 · Evaluate (end-to-end with the real detector)</h3>
      <pre>python -m mamoe eval --stress --detector --threads 4</pre>
      <h3>4 · Real-time stream on an emulated 2-CPU device</h3>
      <pre>python -m mamoe stream --images a.jpg,b.jpg --frames 40 --fps 2 ^
     --budget-ms 3000 --slo-ms 4000 --cpus 2 --threads 2</pre></div>
      <div><h3>Where things are</h3><table><tr><th>Path</th><th>What</th></tr>
      <tr><td><code>mamoe/beliefs.py</code></td><td>belief-revision maths (pure)</td></tr>
      <tr><td><code>mamoe/agents/router.py</code></td><td>gate, contract net, budget-aware</td></tr>
      <tr><td><code>mamoe/agents/aggregator.py</code></td><td>moderator, rounds, juror, contested</td></tr>
      <tr><td><code>mamoe/experts/</code></td><td>VLM, pixel, geometry agents</td></tr>
      <tr><td><code>mamoe/realtime.py</code></td><td>queue, cache, run_stream</td></tr>
      <tr><td><code>mamoe/usage_log.py</code></td><td>MoE usage / resource log</td></tr>
      <tr><td><code>blockgram_multiagent.drawio</code></td><td>7 editable diagram pages</td></tr>
      <tr><td><code>docs/diagrams/</code></td><td>PNGs (+ <code>drawio/</code> big exports)</td></tr>
      <tr><td><code>tests/</code></td><td>unit tests (no model needed)</td></tr></table>
      <div class="good"><b>Tip:</b> read <code>outputs/*_transcript.md</code> after a run: it contains the Mermaid sequence diagram and every message.</div></div></div>""", "commands"))
    # ---- cheat sheet
    P.append(page("Interview cheat sheet — the hard questions", """
      <table><tr><th style="width:34%">Question</th><th>Staff-level answer in one breath</th></tr>
      <tr><td class="k">Is this a real MoE?</td><td>No — system-level conditional computation with a hand-built gate; no learned router or load-balancing loss. Same idea as Mixtral, different mechanism.</td></tr>
      <tr><td class="k">Did debate beat voting?</td><td>No. On real COCO images (N = 59) debate 0.63 was worse than vote-only 0.75 (8 items lost, 1 gained, p = 0.04) and than the best single VLM 0.93. Cause: the gate trusted a pixel agent that is 0.42 on real scenes. I kept the baselines that exposed it.</td></tr>
      <tr><td class="k">What breaks it?</td><td>An over-confident wrong agent wins concessions; correlated experts; uncalibrated confidence. Detect with reliability diagrams and an injected wrong-peer test.</td></tr>
      <tr><td class="k">Why geometric pooling?</td><td>Product of beliefs = Bayes with independent evidence; a confident ‘no’ vetoes. Floor 0.02 prevents absolute vetoes.</td></tr>
      <tr><td class="k">What dominates latency?</td><td>The vision encoder (0.6–1.1 s per crop, ≈ 90 %). Levers: fewer crops, temporal cache, deadline, 2 threads.</td></tr>
      <tr><td class="k">Why not quantise everything?</td><td>int8/fp16 vision encoders do not run on the CPU provider; bnb4 was slower than fp32. Measure on the target runtime.</td></tr>
      <tr><td class="k">How do you know it works?</td><td>Held-out conditions, end-to-end with the real detector, paired comparisons, and a state-leak bug I found by replaying one item in isolation.</td></tr>
      <tr><td class="k">What next with one week?</td><td>200+ labelled crops · ECE + temperature scaling · inject-wrong-peer test · learned gate · real-footage stream test · ARM/NPU run.</td></tr>
      <tr><td class="k">How did you validate the Amba port?</td><td>Prompt ids and pixels match the Hugging Face processor; compared logits step by step and found the graph writes new keys at sum(mask) − 1, so the cache is right-padded, not the C++ left-padded slide. Emulated answer equals the reference ('red.'). The compiled flexibin is still unverified.</td></tr></table>
      <div class="warn"><b>Do not say:</b> “state of the art”, “debate always improves accuracy”, “production-ready on ARM”, or draw conclusions from small N without intervals and paired tests.</div>""", "rehearse out loud"))
    P.extend(skills_page())
    return ("<!doctype html><html><head><meta charset='utf-8'><title>Multi-Agent MoE guide</title><style>" + CSS + "</style></head><body>" + "".join(P) + "</body></html>")


def preview(pages: list[int], browser: str) -> None:
    """Screenshot single pages (1-based) of the guide to check for clipped content: docs/_preview_<n>.png"""
    base = HTML_PATH.read_text(encoding="utf-8")
    for n in pages:
        css = f"<style>section.page{{display:none}} section.page:nth-of-type({n}){{display:block}} body{{background:#fff}}</style>"
        tmp = HTML_PATH.with_name(f"_preview_{n}.html")
        tmp.write_text(base.replace("</head>", css + "</head>"), encoding="utf-8")
        png = HTML_PATH.with_name(f"_preview_{n}.png")
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files", "--window-size=1123,794",
                        "--virtual-time-budget=15000", f"--screenshot={png}", uri(tmp)], capture_output=True, timeout=120, check=False)
        tmp.unlink(missing_ok=True)
        print("preview", png.name, png.exists())


def main() -> int:
    HTML_PATH.write_text(build(), encoding="utf-8")
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if browser is None:
        print("No Edge/Chrome found; open", HTML_PATH, "and print to PDF (A4 landscape, no margins).")
        return 1
    if "--preview" in sys.argv:
        preview([int(a) for a in sys.argv[sys.argv.index("--preview") + 1:]], browser)
        return 0
    if OUT_PDF.exists():
        OUT_PDF.unlink()
    cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
           f"--print-to-pdf={OUT_PDF}", "--virtual-time-budget=20000", uri(HTML_PATH)]
    try:
        subprocess.run(cmd, capture_output=True, timeout=180, check=False)
    except subprocess.TimeoutExpired:
        pass
    if not OUT_PDF.exists():
        print("[FAIL] no PDF produced")
        return 1
    print(f"wrote {OUT_PDF}  ({OUT_PDF.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
