"""Builds amba/docs/ONNX_to_Flexibin_Guide.pdf (A4 landscape) + two PNG diagrams. Written from general knowledge of the ADK flow; contains no
paths, names or text copied from any private document.

    python docs/make_flexibin_guide.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "multi_agent_moe" / "scripts"))
from make_report_figures import C, INK, MUTED, arrow, box, canvas, group  # noqa: E402

DIAG = HERE / "diagrams"
PDF = HERE / "ONNX_to_Flexibin_Guide.pdf"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]


def save(fig, name):
    DIAG.mkdir(parents=True, exist_ok=True)
    fig.savefig(DIAG / f"{name}.png", dpi=200, facecolor="white")


def fig_flow():
    fig, ax = canvas()
    ax.text(2, 53.5, "ONNX → flexibin with the CVflow ADK: the whole flow", fontsize=22, fontweight="bold", color=INK)
    steps = [("1  FP32 ONNX", "3 graphs: vision · embed · decoder\n(not the int8 / q4 files)", C["input"]),
             ("2  Freeze shapes", "static dims · int64→int32\nbool→uint8 inputs", C["detect"]),
             ("3  Calibration bins", "real images + prompts run\nthrough the ORIGINAL graphs", C["pixel"]),
             ("4  Makefile.in", "one config per model\n(variables only, no rules)", C["route"])]
    for i, (t, s, c) in enumerate(steps):
        box(ax, 2 + i * 24.5, 39, 22, 9.5, t, s, c, 12, 9)
        if i:
            arrow(ax, (2 + i * 24.5 - 2.5, 43.7), (2 + i * 24.5, 43.7))
    steps2 = [("5  remoteconfig", "creates the working\n'demo' directory", C["route"]),
              ("6  make cvb", "parser → SGL / layer optimiser (DRA)\n→ VAS → VPU compiler → CV DAG", C["mod"]),
              ("7  Run directory", "<network>_<UID>_bub_run_dir\ncontains the flexibin", C["out"]),
              ("8  Verify", "ADES simulation (make ades_cvb)\nthen run on the board", C["ok"])]
    for i, (t, s, c) in enumerate(steps2):
        box(ax, 2 + i * 24.5, 22, 22, 9.5, t, s, c, 12, 9)
        if i:
            arrow(ax, (2 + i * 24.5 - 2.5, 26.7), (2 + i * 24.5, 26.7))
    arrow(ax, (86, 39), (14, 31.7), "", rad=0.0, color=MUTED, ls="--")
    group(ax, 2, 5, 96, 13.5, "WHERE THE PRECISION COMES FROM", C["warn"])
    ax.text(4, 12.5, "• DRA (dynamic range analysis) runs your calibration inputs through the network and chooses a number format per layer.", fontsize=10.5, color=INK)
    ax.text(4, 9.5, "• Force a format for speed or accuracy:  act-force-fp16 / coeff-force-fp16 (safest)  →  fx16  →  fx8 (fastest, needs an accuracy check).", fontsize=10.5, color=INK)
    ax.text(4, 6.6, "• Calibration data decides the ranges: for a VLM use real image + prompt tensors, not random noise.", fontsize=10.5, color=INK)
    save(fig, "flexibin_flow")


def fig_vlm():
    fig, ax = canvas()
    ax.text(2, 53.5, "A large VLM is not one graph: three flexibins + a host loop", fontsize=22, fontweight="bold", color=INK)
    box(ax, 2, 36, 26, 13, "vision_encoder", "in: pixel_values [1,1,3,512,512]\n    pixel_attention_mask\nout: image_features [1,64,576]", C["detect"], 12, 8.8)
    box(ax, 2, 19, 26, 13, "embed_tokens", "in: input_ids [1,1]\nout: inputs_embeds [1,1,576]", C["pixel"], 12, 8.8)
    box(ax, 38, 28, 32, 21, "decoder_model_merged", "in (63): inputs_embeds · attention_mask · position_ids\n       + 60 past_key_values [1,3,256,64]\nout (61): logits [1,1,49280]\n       + 60 present [1,3,257,64]", C["mod"], 12, 8.8)
    box(ax, 78, 28, 20, 21, "Host (CPU)", "tokenizer · prompt\nimage preprocessing\ngreedy argmax\nKV window update", C["out"], 12, 9)
    arrow(ax, (28, 42.5), (38, 42.5), "features", fs=9)
    arrow(ax, (28, 25.5), (38, 33.5), "embeddings", fs=9)
    arrow(ax, (70, 38.5), (78, 38.5), "logits", fs=9)
    arrow(ax, (78, 31), (70, 31), "token, KV", fs=9, off=(0, -1.3))
    group(ax, 2, 2, 96, 14.5, "WHY THIS NEEDS CARE FOR LARGE MODELS", C["bad"])
    for i, t in enumerate(("Static shapes only: a growing KV cache becomes a fixed window (here 256 slots) and the decoder runs ONE token per call, so the prompt costs ~86 runs.",
                           "Many IO tensors: 63 inputs and 61 outputs are generated in a loop; check your ADK's limits and the order of tensors in the flexibin shapes file.",
                           "Data-dependent ops (NonZero, Gather / Scatter patterns) may not parse: use graph surgery or edit the graph so the mask branch disappears.")):
        ax.text(4, 12.6 - i * 3.3, "• " + t, fontsize=10, color=INK)
    save(fig, "flexibin_vlm")


CSS = """@page{size:A4 landscape;margin:0}*{box-sizing:border-box}body{margin:0;font-family:'Segoe UI',Arial,sans-serif;color:#1f2937;font-size:10.3pt}
.page{width:297mm;height:210mm;padding:9mm 12mm;page-break-after:always;position:relative;overflow:hidden}
.bar{background:#2d3b4e;color:#fff;padding:3mm 5mm;border-radius:2mm;font-size:15pt;font-weight:700}
h3{margin:3mm 0 1.2mm;font-size:12pt}p{margin:1.2mm 0;line-height:1.38}table{border-collapse:collapse;width:100%;font-size:9.2pt}
th{background:#2d3b4e;color:#fff;text-align:left;padding:1.8mm 2.4mm}td{padding:1.6mm 2.4mm;border-bottom:1px solid #e5e7eb;vertical-align:top}td.k{font-weight:700;background:#f3f4f6;white-space:nowrap}
code,pre{font-family:Consolas,monospace;font-size:8.7pt}pre{background:#111827;color:#e5e7eb;padding:2.6mm;border-radius:2mm;line-height:1.35;white-space:pre-wrap;margin:1.2mm 0}
.warn{background:#fef2f2;border-left:1.4mm solid #dc2626;padding:1.8mm 3mm;margin:2mm 0;font-size:9.4pt}.good{background:#ecfdf5;border-left:1.4mm solid #059669;padding:1.8mm 3mm;margin:2mm 0;font-size:9.4pt}
.grid{display:flex;gap:5mm}.grid>div{flex:1}img{max-width:100%;border:1px solid #e5e7eb;border-radius:2mm;display:block;margin:2mm auto}
.cover{background:linear-gradient(135deg,#1e293b,#334155 55%,#0f766e);color:#fff;padding:24mm 20mm}.cover h1{font-size:32pt;margin:16mm 0 3mm;line-height:1.1}.cover h2{font-weight:400;font-size:14pt;opacity:.9}
.foot{position:absolute;bottom:3mm;left:12mm;right:12mm;font-size:7.5pt;color:#9ca3af;display:flex;justify-content:space-between}"""


_PAGE = [1]


def pg(_unused, title, body):
    """Auto-numbered page: the section number is the page number minus the cover; any leading 'N · ' in the title is replaced."""
    _PAGE[0] += 1
    t = re.sub(r"^\d+\s·\s", "", title)
    return (f'<section class="page"><div class="bar">{_PAGE[0] - 1} · {t}</div>{body}'
            f'<div class="foot"><span>ONNX to flexibin · concepts for large VLMs</span><span>{_PAGE[0]}</span></div></section>')


def fig_soc():
    fig, ax = canvas()
    ax.text(2, 53.5, "The target SoC and CVflow's streaming idea (simplified block diagram)", fontsize=20, fontweight="bold", color=INK)
    group(ax, 2, 8, 46, 42, "SoC (CV3-AD685 class)", C["route"])
    box(ax, 4, 41, 13, 6, "HSM", "security", C["out"], 11, 8.5)
    box(ax, 18.5, 41, 15, 6, "Safety CPU", "Cortex-R52", C["out"], 11, 8.5)
    box(ax, 35, 41, 11, 6, "Codec", "H.264/5", C["out"], 11, 8.5)
    box(ax, 4, 33, 29.5, 6, "12× Cortex-A78AE", "runs the Python host", C["input"], 11, 8.5)
    box(ax, 35, 33, 11, 6, "GPU", "", C["out"], 11, 8.5)
    box(ax, 4, 11, 8, 19, "ISP", "", C["detect"], 11, 8.5)
    box(ax, 13.5, 11, 22, 19, "CVflow", "3 NVP (neural)\n2 GVP (vector)\non-chip memory\n+ partial buffers", C["mod"], 11, 8.5)
    box(ax, 37, 11, 9, 19, "Stereo\nOptical\nflow", "", C["detect"], 10, 8)
    box(ax, 2, 1.2, 46, 5, "LPDDR5/5X DRAM  (256-bit path, shared by every engine)", "", C["infra"], 11)
    arrow(ax, (25, 11), (25, 6.3), "all engines share it", fs=8.5, off=(7, 0), style="<|-|>")
    group(ax, 52, 8, 46, 42, "STREAMING vs LAYER-BY-LAYER", C["warn"])
    ax.text(54, 44, "Layer by layer: every intermediate result goes to DRAM and back", fontsize=10, color=INK, fontweight="bold")
    for i, t in enumerate(("layer 1", "layer 2", "layer 3")):
        box(ax, 54 + i * 14.5, 36, 10, 5, t, "", C["bad"], 10)
        if i:
            arrow(ax, (54 + i * 14.5 - 4.5, 38.5), (54 + i * 14.5, 38.5))
    box(ax, 54, 29, 42, 3.4, "DRAM: input, result 1, result 2, output  = 4 trips", "", C["infra"], 9.5)
    ax.text(54, 24.5, "Streaming: layers run back to back on-chip, partial buffers hold the results", fontsize=10, color=INK, fontweight="bold")
    for i, t in enumerate(("layer 1", "layer 2", "layer 3")):
        box(ax, 54 + i * 14.5, 17.5, 10, 5, t, "", C["ok"], 10)
        if i:
            arrow(ax, (54 + i * 14.5 - 4.5, 20), (54 + i * 14.5, 20), "PB", fs=8)
    box(ax, 54, 11, 42, 3.4, "DRAM: input and output only  = 2 trips", "", C["infra"], 9.5)
    save(fig, "flexibin_soc")


def fig_inside():
    fig, ax = canvas()
    ax.text(2, 53.5, "Inside make cvb: from your network to a CV DAG (stages as the toolchain presents them)", fontsize=20, fontweight="bold", color=INK)
    group(ax, 2, 24, 74, 26, "PREPARE  →  OPTIMISE  →  BUILD  (host, no board needed)", C["route"])
    stages = [("Prepare", "your model: ONNX / PyTorch /\nTF / Caffe · optional pruning\nand QAT happen HERE", C["input"]),
              ("Parser", "reads the graph into the\nADK's internal form\n(ONNX path in this project)", C["detect"]),
              ("SGL + layer\noptimiser", "graph clean-up, fusion,\nDRA picks number formats\n(fp16 / fx16 / fx8)", C["pixel"]),
              ("VAS code", "layers become vector-\nprocessor code", C["vlm"]),
              ("VPU compiler", "schedules it onto the\nvector engines\n→ CV DAG", C["mod"])]
    for i, (t, s, c) in enumerate(stages):
        box(ax, 4 + i * 14.4, 27, 13, 17.5, t, s, c, 10.5, 8)
        if i:
            arrow(ax, (4 + i * 14.4 - 1.4, 35.7), (4 + i * 14.4, 35.7))
    box(ax, 80, 36, 18, 12, "CV DAG", "the compiled graph\n→ packed as a flexibin", C["ok"], 12, 9)
    arrow(ax, (76, 38), (80, 40.5))
    box(ax, 80, 24, 18, 9, "Simulator (ADES)", "run the DAG without a board", C["warn"], 11, 8.5)
    arrow(ax, (89, 36), (89, 33.2), style="<|-|>")
    group(ax, 2, 4, 96, 16, "HOST APPLICATION (separate from the model)", C["out"])
    box(ax, 4, 6, 28, 8, "Your app code", "Python here (amba_vlm) or C++", C["input"], 10.5, 8.5)
    box(ax, 36, 6, 28, 8, "ARM compiler / interpreter", "builds / runs the host side", C["out"], 10.5, 8.5)
    box(ax, 68, 6, 28, 8, "Board (CPU + CVflow)", "loads the flexibin, runs the DAG", C["mod"], 10.5, 8.5)
    arrow(ax, (32, 10), (36, 10))
    arrow(ax, (64, 10), (68, 10))
    arrow(ax, (89, 24), (89, 14.2), "flexibin", fs=8.5, off=(5, 0))
    save(fig, "flexibin_inside")


def html() -> str:
    u = lambda n: (DIAG / f"{n}.png").resolve().as_uri()
    P = ['<section class="page cover"><h1>ONNX → Flexibin<br>for large VLM architectures</h1><h2>How the ADK turns a neural network into a DAG you can run on the board, what a Makefile.in really is, '
         'and what changes when the model is a vision-language model.</h2><p style="margin-top:14mm;font-size:11pt;max-width:230mm;line-height:1.5">'
         'Written from general knowledge of the Ambarella CVflow ADK flow. It contains no paths, names or text from private documents. The conversion script '
         '(<code>onnx_to_flexibin/onnx_to_flexibin.sh</code>) has not been run by the author: there was no SDK. Everything marked VERIFY must be checked on your SDK.</p></section>']
    P.append(pg(2, "1 · The flow in one page", f'<img style="max-height:150mm" src="{u("flexibin_flow")}"><p>A <b>flexibin</b> is the compiled, board-ready container of a network: the DAG of CVflow tasks, its quantised coefficients and the metadata the runtime needs '
             '(tensor names, shapes, formats). The ADK produces it from your ONNX file in one command, <code>make cvb</code>, after you describe the model in a configuration file.</p>'))
    P.append(pg(2, "2 · What happens inside make cvb", f'<img style="max-height:112mm" src="{u("flexibin_inside")}">'
             """<div class="grid"><div><p><b>Before the parser:</b> pruning and quantisation-aware training (QAT) are done in your training framework; the ADK then still runs its own post-training quantisation (DRA) on the result. A QAT model is a good start for fx8.</p></div>
      <div><p><b>Where the Makefile variables act:</b> the parser stage reads the ONNX file and layer names; the optimiser stage uses the DRA mode / options and your calibration bins; extra compiler options for the VAS and superdag stages have their own variables (leave empty unless you must tune).</p></div></div>"""))
    P.append(pg(3, "2 · The target SoC and CVflow streaming", f'<img style="max-height:132mm" src="{u("flexibin_soc")}">'
             """<div class="grid"><div><p><b>Streaming:</b> CVflow can run several layers back to back without going to DRAM; <b>partial buffers</b> in on-chip memory hold the intermediate results.
             The compiler decides the schedule: your job is to give it a graph it can stream (static shapes, supported operators).</p></div>
      <div><p><b>Vector engines:</b> the AI compute block has 3 NVP (neural) and 2 GVP (general vector) engines, each VPU made of several data engines, orchestrated by the vision ORC cores.
      An operator the neural path cannot take may need another engine or the host: VERIFY per operator when a parse fails.</p></div></div>"""))
    P.append(pg(4, "3 · Why memory traffic is part of the design", """
      <div class="grid"><div><h3>Blocks that matter for this project</h3><table><tr><th>Block</th><th>Role</th></tr>
      <tr><td class="k">CVflow (3 NVP + 2 GVP)</td><td>runs the compiled DAG</td></tr>
      <tr><td class="k">12× Cortex-A78AE</td><td>runs the Python host: tokenizer, prompt, preprocessing, argmax, KV bookkeeping</td></tr>
      <tr><td class="k">Cortex-R52 safety CPU, HSM</td><td>safety and security island: not where the VLM runs; relevant to what a severity-critical decision may depend on</td></tr>
      <tr><td class="k">ISP / scaler</td><td>use it for the 512×512 resize instead of the CPU when possible</td></tr>
      <tr><td class="k">LPDDR5/5X DRAM, 256-bit</td><td>shared by all engines: bandwidth, not arithmetic, is often the limit</td></tr></table></div>
      <div><h3>The KV cache is a DRAM-traffic problem (DERIVED, fp32)</h3>
      <table><tr><th>Quantity</th><th>Value</th></tr><tr><td>one KV tensor [1,3,256,64] float32</td><td>196,608 B</td></tr><tr><td>60 tensors (30 layers × key/value)</td><td><b>11.8 MB</b> read per decoder step</td></tr>
      <tr><td>present.* written back</td><td>≈ 11.8 MB per step</td></tr><tr><td>prompt of 86 tokens (prefill, one token per run)</td><td>≈ <b>1.0 GB read + 1.0 GB written</b></td></tr>
      <tr><td>copying present → past on the host each step</td><td>another read + write of the same size</td></tr></table>
      <div class="warn"><b>Streaming does not remove this.</b> Partial buffers keep <i>intermediate activations</i> on-chip; the KV cache is state that persists across runs and (at ~12 MB per step; on-chip size: check your chip) is unlikely to stay on-chip, so it is DRAM traffic every step.
      Levers to evaluate on the board: fp16 KV (halves it), a shorter prompt (fewer image tokens), a smaller window, fewer / merged cache tensors, and removing the host-side <code>past ← present</code> copy by aliasing output to input buffers if your SDK allows it (VERIFY).</div></div></div>"""))
    P.append(pg(5, "4 · Makefile.in: what it is and the basics you need", """
      <div class="grid"><div><p>The ADK's <b>Makefile.in</b> is <i>not</i> a normal Makefile with build rules. It is a <b>configuration file written in Makefile syntax</b>: a list of variable
      assignments the ADK reads, then it <code>include</code>s its own internal makefile that holds the rules. You never write the rules.</p>
      <table><tr><th>Syntax</th><th>Meaning</th></tr>
      <tr><td class="k"><code>VAR = value</code></td><td>set a variable (first assignment)</td></tr>
      <tr><td class="k"><code>VAR += value</code></td><td><b>append</b>: this is how you list several input / output layers (one line each, same order across related variables)</td></tr>
      <tr><td class="k"><code># comment</code></td><td>ignored</td></tr>
      <tr><td class="k"><code>include Makefile.internal_cfg</code></td><td>pull in the ADK's rules; keep it at the end</td></tr>
      <tr><td class="k"><code>@srcdir@</code></td><td>placeholder replaced when the working directory is created (absolute paths work too)</td></tr></table>
      <div class="warn"><b>Order matters.</b> For a model with several inputs, the n-th <code>LAYER</code>, <code>DIR</code>, <code>DF</code>, <code>CF</code> and <code>DIM</code> lines must all describe the same n-th input.</div></div>
      <div><h3>The variable groups (what to set, in order)</h3><table><tr><th>Group</th><th>Typical variables</th><th>Purpose</th></tr>
      <tr><td class="k">General</td><td>ADK path, network name (≤ 22 chars)</td><td>where the tools are; name of the output</td></tr>
      <tr><td class="k">Parser</td><td>parser type = onnx, the .onnx file</td><td>which front end reads the graph</td></tr>
      <tr><td class="k">Quantisation (DRA)</td><td>mode 2 or 3, option string</td><td>how number formats are chosen (fp16 / fx16 / fx8, coverage, PSNR)</td></tr>
      <tr><td class="k">Test I/O</td><td>input layer names, directories of bins, data format, colour format, dimensions, output layers</td><td>calibration + file-in/file-out test</td></tr>
      <tr><td class="k">Framework</td><td>path to the CVflow framework, CVAPI version</td><td>lets superdag_gen generate code for your chip / OS</td></tr>
      <tr><td class="k">Superdag</td><td>type (plain raw buffer = 7), priority, batch</td><td>how the DAG's input / output are wired</td></tr>
      <tr><td class="k">Advanced</td><td>graph surgery, custom nodes, json pre/post-processing, metadata, protection</td><td>only when the plain flow fails</td></tr></table></div></div>""" ))
    P.append(pg(4, "3 · Data format and dimensions: the two things people get wrong", """
      <div class="grid"><div><h3>Data format (4 numbers)</h3><p><code>sign , datasize , expoffset , expbits</code></p><table><tr><th>You have</th><th>Write</th></tr>
      <tr><td>uint8</td><td><code>0,0,0,0</code></td></tr><tr><td>int8</td><td><code>1,0,0,0</code></td></tr><tr><td>int32</td><td><code>1,2,0,0</code></td></tr>
      <tr><td>float16</td><td><code>1,1,0,4</code></td></tr><tr><td>float32</td><td><code>1,2,0,7</code></td></tr></table>
      <div class="warn"><b>There is no 64-bit integer.</b> ONNX token ids, attention masks and position ids are int64. The script inserts <code>Cast</code> nodes so the graph <i>exposes</i> int32 inputs and casts back to int64 inside. Bool inputs become uint8 the same way. Your host code must then send int32 / uint8 (<code>dtypes</code> in the YAML).</div></div>
      <div><h3>Dimensions: always 4-D, P,D,H,W</h3><p>The ADK describes an input as <b>Plane, Depth (channels), Height, Width</b>. A 5-D tensor must lose its leading ones; a short tensor is padded on the left with ones.</p>
      <table><tr><th>ONNX shape</th><th>ADK dim</th></tr><tr><td>[1,1,3,512,512]</td><td><code>1,3,512,512</code></td></tr><tr><td>[1,1] (token id)</td><td><code>1,1,1,1</code></td></tr>
      <tr><td>[1,1,576] (embedding)</td><td><code>1,1,1,576</code></td></tr><tr><td>[1,257] (mask)</td><td><code>1,1,1,257</code></td></tr><tr><td>[1,3,256,64] (KV)</td><td><code>1,3,256,64</code></td></tr></table>
      <p>Colour format <code>2</code> (binary) means the file is fed as-is, with no colour conversion: correct for a VLM, whose "image" is already a normalised tensor.</p>
      <div class="good">The script derives all of this from the frozen ONNX itself (<code>py_describe</code>), so the table above is generated, not typed.</div></div></div>"""))
    P.append(pg(5, "4 · What changes for a large VLM", f'<img style="max-height:96mm" src="{u("flexibin_vlm")}">'
             """<table><tr><th>Problem</th><th>Why it appears</th><th>What the script / you do</th></tr>
      <tr><td class="k">Dynamic shapes</td><td>batch, sequence and cache length are symbolic in the exported graph</td><td>freeze every dimension (static window of 256 KV slots, one token per run)</td></tr>
      <tr><td class="k">Quantised ONNX files</td><td>int8 / q4 / bnb4 use ONNX Runtime-specific operators</td><td>always convert the FP32 originals; the ADK quantises itself (DRA)</td></tr>
      <tr><td class="k">Data-dependent ops</td><td>vision encoder selects patches with a mask (NonZero)</td><td>VERIFY; remove the mask branch (all ones) or use graph surgery, pass it as the prepared graph</td></tr>
      <tr><td class="k">63 inputs / 61 outputs</td><td>30 layers × key / value, in and out</td><td>generated in a loop; if your ADK limits IO count, pack the KV tensors</td></tr>
      <tr><td class="k">KV layout</td><td>where valid tokens sit in the fixed window</td><td>measured: right-padded for these graphs; verify on the board (see KV_LAYOUT_FINDING.md)</td></tr>
      <tr><td class="k">Calibration</td><td>ranges depend on the data</td><td>real image + prompt tensors captured from the ORIGINAL graphs</td></tr></table>"""))
    P.append(pg(6, "5 · Running the script, and what you get", """
      <div class="grid"><div><h3>Commands</h3><pre>export ONNX_DIR=/path/to/onnx          # FP32 originals
export BUB_FWK_DIR=/path/to/ambacv      # CVflow framework dir
export CALIB_IMAGES=/path/to/images     # 4-16 representative images
export TOKENIZER_JSON=/path/to/tokenizer.json

DRY_RUN=1 ./onnx_to_flexibin.sh all     # read every command first
./onnx_to_flexibin.sh all               # check, freeze, calib, config, build, collect
./onnx_to_flexibin.sh sim --only decoder   # optional: ADES simulation
./onnx_to_flexibin.sh build --only vision  # re-run one model</pre>
      <p>Under the hood, for each model it does what you would do by hand: <code>mkdir demo; cd demo; remoteconfig &lt;project&gt;; make cvb</code>.</p></div>
      <div><h3>Outputs</h3><table><tr><th>Path</th><th>What</th></tr><tr><td class="k"><code>work/fixed/</code></td><td>frozen ONNX per model</td></tr><tr><td class="k"><code>work/calib/&lt;role&gt;/&lt;input&gt;/</code></td><td>calibration bins</td></tr>
      <tr><td class="k"><code>work/&lt;role&gt;/proj/Makefile.in</code></td><td>generated ADK config</td></tr><tr><td class="k"><code>work/&lt;role&gt;/demo/out/</code></td><td>ADK output incl. the run directory</td></tr>
      <tr><td class="k"><code>flexibin_out/*.flexibin</code></td><td>the three files the board loads</td></tr><tr><td class="k"><code>flexibin_out/*_meta/</code></td><td>shape json: check tensor order and dtypes against the YAML</td></tr></table>
      <div class="warn"><b>Not run.</b> The author had no SDK. Expect to adjust: tensor names, the shape of a graph the parser rejects, option strings. The header of the script lists the VERIFY items.</div></div></div>"""))
    P.append(pg(7, "6 · Verify, simulate, deploy, profile (the ADK loop)", """
      <table><tr><th>Stage</th><th>Command (on the build server)</th><th>What it tells you</th></tr>
      <tr><td class="k">Compile</td><td><code>make cvb</code></td><td>does the graph parse, quantise and compile? produces the run directory</td></tr>
      <tr><td class="k">Simulate</td><td><code>make ades_cvb</code> (eval mode 0 = bit-exact with hardware, slower; 1 = faster, close)</td><td>numerics without a board; compare with the ONNX output</td></tr>
      <tr><td class="k">Debug</td><td>simulation with all intermediate buffers dumped</td><td>find the first layer where accuracy drops</td></tr>
      <tr><td class="k">Run on board</td><td>copy the run directory to the SD card and run its <code>run.sh</code>; or push over Ethernet where the SDK supports it</td><td>real output files to compare with the simulation</td></tr>
      <tr><td class="k">Profile</td><td>generate the profiling run directory, run it on the board, then run the layer profiler</td><td>cycles per layer, DRAM traffic: where the time goes</td></tr></table>
      <div class="grid"><div><h3>Accuracy ladder for a VLM</h3><p>1) fp16 everywhere (reference) → 2) compare logits of the first decode step against ONNX Runtime → 3) try fx16, then fx8 on the decoder only → 4) re-check the generated text on 20+ prompts, not just logits.</p></div>
      <div><h3>When make cvb fails</h3><p>Keep the error log and the whole demo directory (that is what the vendor will ask for). Typical causes: an unsupported operator (use graph surgery or edit the graph), a non-static shape, a layer name the parser dislikes, a wrong framework path.</p></div></div>"""))
    P.append(pg(8, "7 · Interview angle and the checklist to carry to the board", """
      <div class="grid"><div><h3>Questions to be ready for</h3><table><tr><th>Question</th><th>Short answer</th></tr>
      <tr><td class="k">Why three flexibins?</td><td>the vision encoder runs once per crop; embed and decoder run per token; static graphs cannot share a dynamic loop</td></tr>
      <tr><td class="k">Why is prefill slow?</td><td>one token per run: ~86 decoder runs for the prompt instead of one batched pass</td></tr>
      <tr><td class="k">Why not convert the int8 ONNX?</td><td>runtime-specific operators; the ADK quantises with DRA</td></tr>
      <tr><td class="k">How do you choose precision?</td><td>fp16 reference, then fx16 / fx8 on the most expensive graph, judged on end-to-end text, not one tensor</td></tr>
      <tr><td class="k">How did you validate the port?</td><td>compared logits step by step until the first divergence; found the graph writes new keys at sum(mask)−1, so the cache is right-padded</td></tr></table></div>
      <div><h3>Verify on the board (checklist)</h3><ul style="line-height:1.55;margin:1mm 0;padding-left:5mm"><li>Python binding: module, class and call names (YAML <code>sdk.*</code>)</li><li>Flexibin tensor order and dtypes vs the shape json</li>
      <li>Does the vision graph parse with the mask branch (NonZero)?</li><li>KV layout: dump <code>present.0.key</code> after step 0 (non-zero row at slot 0 = right-padded)</li><li>Any CMA cache-maintenance calls needed (YAML hooks)</li>
      <li>Measured vision / prefill / decode times → replace the severity latency placeholders</li><li>Accuracy of the text on a small prompt set, per precision</li></ul>
      <div class="good">Partial / circular buffers: if your SDK offers them for the KV cache, they change the layout convention: re-check <code>kv_layout</code> and the update rule.</div></div></div>"""))
    return "<!doctype html><html><head><meta charset='utf-8'><style>" + CSS + "</style></head><body>" + "".join(P) + "</body></html>"


def main() -> int:
    fig_flow()
    fig_vlm()
    fig_soc()
    fig_inside()
    h = HERE / "_guide.html"
    h.write_text(html(), encoding="utf-8")
    b = next((x for x in BROWSERS if Path(x).exists()), None)
    if b is None:
        print("no Edge/Chrome: open", h, "and print to PDF")
        return 1
    PDF.unlink(missing_ok=True)
    try:
        subprocess.run([b, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files", f"--print-to-pdf={PDF}",
                        "--virtual-time-budget=15000", h.resolve().as_uri()], capture_output=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        pass
    h.unlink(missing_ok=True)
    print("wrote", PDF if PDF.exists() else "FAILED", f"({PDF.stat().st_size / 1e6:.1f} MB)" if PDF.exists() else "")
    return 0 if PDF.exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
