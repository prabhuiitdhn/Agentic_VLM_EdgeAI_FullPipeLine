"""Page definitions for blockgram.drawio. Coordinates are in draw.io pixels (page = w × h)."""
from __future__ import annotations

from drawio_lib import Page

LEGEND = [("blue", "Input · config · outputs"), ("orange", "Agent (plan → act → observe)"), ("green", "Perception · hot path"),
          ("purple", "VLM · cold path"), ("yellow", "Memory · selection"), ("teal", "C++ · edge runtime"),
          ("red", "Guard rails · failure handling")]


def banner(p: Page, title: str, subtitle: str = "") -> None:
    p.box("banner", 40, 20, p.w - 80, 52, title, "dark", size=18, bold_all=True, head=False)
    if subtitle:
        p.text("sub", 40, 76, p.w - 80, 22, subtitle, size=12, color="#555555")


def legend(p: Page, y: int) -> None:
    x = 40
    for n, (kind, label) in enumerate(LEGEND):
        p.box(f"lg{n}", x, y, 18, 18, "", kind, head=False)
        p.text(f"lgt{n}", x + 22, y - 2, 200, 22, label, size=11)
        x += 232


def lane(p: Page, i: str, x, y, w, h, title: str, sub: str = "", sub_x: int = 300) -> None:
    """Panel with a SHORT title (so connectors never cross it) and a gray subtitle placed to its right."""
    p.panel(i, x, y, w, h, title)
    if sub:
        p.text(i + "_sub", sub_x, y + 4, w - (sub_x - x) - 20, 24, sub, size=12, color="#666666")


# ====================================================================================== PAGE 1
def page1() -> Page:
    p = Page("p1", "1 · End-to-End Pipeline", 1700, 1190)
    banner(p, "EdgeVLM — End-to-End Pipeline: prompt → agent → detector → VLM → report",
           "Python + ONNX Runtime for the agent and VLM · C++ ONNX Runtime runtime for the detector · timings measured on an i7-11850H CPU (docs/BENCHMARKS.md)")
    legend(p, 104)

    lane(p, "L1", 40, 136, 1620, 150, "STAGE 1 · GOAL", "user request → structured Task · config → object graph", 260)
    p.box("prompt", 70, 176, 230, 100, "User prompt\n“Find the people and describe their color and position”", "blue")
    p.box("goal", 335, 176, 270, 100, "RuleGoalParser (agent/goal.py)\nverbs → noun phrases (regex)\nLabelResolver: exact → synonym\n→ plural → fuzzy", "blue")
    p.box("task", 640, 176, 235, 100, "Task\ntargets = [person]\nunresolved = []\naspects = [color, position]", "blue")
    p.box("image", 910, 176, 210, 100, "Image / video frame\nBGR uint8 H×W×3\nJPG · PNG · MP4 · frame folder", "blue")
    p.box("config", 1150, 176, 240, 100, "AppConfig (pydantic YAML)\nruntime · detector · vlm\nagent · cache · typos fail fast", "gray")
    p.box("factory", 1420, 176, 210, 100, "pipeline/factory.py\ncomposition root: wires\ndetector · VLM · planner · tools", "gray")

    lane(p, "L2", 40, 316, 1620, 200, "STAGE 2 · AGENT", "plan → act → observe · every tool result returns to the agent as an Observation", 460)
    p.box("agent", 70, 366, 270, 130, "PerceptionAgent (agent.py)\nrun_frame(task, image)\nmax_steps · time budget · VLM budget\nrepeat guard · forced finish\n→ a report is always produced", "orange")
    p.box("planner", 375, 366, 270, 130, "Planner (Strategy)\nRulePlanner = state machine (default)\nLlmPlanner = picks among LEGAL\nactions · skips LLM if 1 option", "orange")
    p.box("state", 680, 366, 240, 130, "AgentState\ntask · image · conf_threshold\ndetections · selected\ndescriptions · steps · vlm_calls", "orange")
    p.box("tools", 955, 366, 380, 130, "Tools (Command pattern, registry)\ndetect · detect_tiled · select_objects\ndescribe_object · describe_scene · finish\nexpected failures → Observation, never a crash", "orange")
    p.box("trace", 1370, 366, 260, 130, "Agent trace (explainability)\n[i] tool(args)  ← thought\n→ observation  (ms)\nsaved in the JSON report", "orange")

    lane(p, "L3", 40, 536, 1620, 210, "STAGE 3 · DETECT", "hot path, every frame · YOLO on ONNX Runtime (Python) or the C++ edgevlm_detect binary", 330)
    p.box("letterbox", 70, 590, 190, 120, "Letterbox\nresize keep aspect\npad 114 → 640×640\nremember scale, pad", "green")
    p.box("ort", 290, 590, 210, 120, "ONNX Runtime\nYOLO .onnx via OrtSession\nproviders · threads\ngraph opt = ALL", "green")
    p.box("decode", 530, 590, 200, 120, "Decode\nv5 · v8/v11 · NMS-free\nauto-detect by label count\nconf filter first", "green")
    p.box("nms", 760, 590, 200, 120, "Per-class NMS\n+ un-letterbox + clip\n→ Detection[ ]\nsorted by score", "green")
    p.box("reflect", 990, 590, 250, 120, "Reflection ladder\n0 hits → lower conf (0.10)\n→ tiled → VLM whole-image\n→ graceful finish", "red")
    p.box("select", 1270, 590, 360, 120, "Select + Track\nIouTracker ids · TopKAreaPolicy\nscore × √(area / image) · min area · top-k\nmax_vlm_calls budget", "yellow")
    p.text("cpp", 70, 716, 1560, 22, "Same algorithms in C++ (cpp/): letterbox.hpp · postprocess.hpp · OrtYoloDetector : IDetector → JSON on stdout → CppCliDetector (Python adapter)", size=11, color="#0e8088")

    lane(p, "L4", 40, 766, 1620, 210, "STAGE 4 · UNDERSTAND", "cold path, only selected crops · SmolVLM-256M on ONNX Runtime · the flow runs right → left", 330)
    p.box("crop", 1440, 820, 190, 130, "Tight crop\npadding 0 (measured:\ncleaner captions than 0.15)", "yellow")
    p.box("memory", 1180, 820, 230, 130, "ObjectMemory\ndHash + mean colour\nhit → 0 VLM calls\nrefresh every N frames", "yellow")
    p.box("proc", 940, 820, 210, 130, "Processor (offline)\nchat template\n64 <image> tokens\nimage_splitting = false", "purple")
    p.box("vlm", 580, 820, 330, 130, "SmolVLM-256M · 3 ONNX models\nvision ≈ 1.1 s (once per crop, cached)\nprefill ≈ 100 ms · decode ≈ 12 ms/token\nKV-cache greedy loop (int8 embed, q4 decoder)", "purple")
    p.box("qa", 350, 820, 200, 130, "Short questions\ncaption + 1 per aspect\nposition = box geometry\n(no VLM call)", "purple")
    p.box("ans", 70, 820, 250, 130, "Answer cleaning\nclean_answer · valid_caption\nretry once if junk\nnever cache invalid", "purple")

    lane(p, "L5", 40, 996, 1620, 170, "STAGE 5 · OUTPUT", "evidence you can show in an interview", 330)
    p.box("report", 70, 1046, 300, 100, "RunReport JSON\ntask · detections · descriptions\nagent_trace · metrics", "blue")
    p.box("png", 400, 1046, 280, 100, "Annotated image\nboxes numbered like the summary\n1:person  2:person …", "blue")
    p.box("summary", 710, 1046, 330, 100, "Final summary (text)\ndescribed objects + attributes\nflags: cached · fallback · stopped early", "blue")
    p.box("bench", 1070, 1046, 280, 100, "Benchmark JSON\nenvironment + config\np50 / p95 per stage", "blue")
    p.box("cli", 1380, 1046, 250, 100, "CLI (cli.py)\ndoctor · describe · run\nvideo · benchmark", "gray")

    e = p.edge
    e("prompt", "goal", out="r", inn="l")
    e("goal", "task", out="r", inn="l")
    e("config", "factory", out="r", inn="l")
    e("task", "agent", out="b", inn=(0.85, 0), points=[(757, 298), (300, 298)], label="goal")
    e("image", "agent", out="b", inn=(0.6, 0), points=[(1015, 304), (232, 304)], label="frame")
    e("agent", "planner", out="r", inn="l", label="plan")
    e("planner", "state", out="r", inn="l", dashed=True, label="reads")
    e("state", "tools", out="r", inn="l", label="act")
    e("tools", "trace", out="r", inn="l", label="record")
    e("tools", "letterbox", out=(0.08, 1), inn=(0.95, 0), points=[(985, 524), (250, 524)], label="detect(conf)")
    e("letterbox", "ort", out="r", inn="l")
    e("ort", "decode", out="r", inn="l")
    e("decode", "nms", out="r", inn="l")
    e("nms", "reflect", out="r", inn="l")
    e("reflect", "select", out="r", inn="l", label="found")
    e("reflect", "tools", out="t", inn=(0.55, 1), dashed=True, color="#b85450", label="0 hits → retry")
    e("select", "crop", out="b", inn="t", label="top-k crops")
    e("crop", "memory", out="l", inn="r")
    e("memory", "proc", out="l", inn="r", label="miss")
    e("proc", "vlm", out="l", inn="r")
    e("vlm", "qa", out="l", inn="r")
    e("qa", "ans", out="l", inn="r")
    e("memory", "ans", out=(0.5, 1), inn=(0.8, 1), points=[(1295, 964), (270, 964)], dashed=True, color="#d6b656", label="hit: reuse description")
    e("ans", "report", out=(0.6, 1), inn=(0.5, 0))
    return p


# ====================================================================================== PAGE 2
def page2() -> Page:
    p = Page("p2", "2 · Agent Loop", 1700, 1190)
    banner(p, "Agent Loop — plan → act → observe, with reflection, budgets and guard rails",
           "agent/agent.py · planner.py · tools.py — the default planner is a deterministic state machine (zero extra model calls); every step is recorded")
    legend(p, 104)

    p.panel("A", 40, 136, 470, 790, "CORE LOOP  (PerceptionAgent.run_frame)")
    p.box("start", 130, 190, 290, 56, "START: task + image + budgets", "green", shape="ellipse", head=False, bold_all=True)
    p.box("plan", 120, 280, 310, 90, "PLAN\nplanner.next_action(state)\nRulePlanner (default) or LlmPlanner", "orange")
    p.box("guard", 120, 410, 310, 90, "GUARD\nunknown tool → failed Observation\nsame action > 2× → forced finish", "red")
    p.box("act", 120, 540, 310, 90, "ACT\ntool.run(state, **args)\nexpected failures → Observation(ok=False)", "orange")
    p.box("obs", 120, 670, 310, 70, "OBSERVE\nStep(action, observation, ms) → trace", "orange")
    p.box("fin", 105, 775, 340, 100, "finished?  or  max_steps /\ntime budget reached?", "yellow", shape="diamond", head=False)
    p.box("end", 130, 884, 290, 40, "FINISH: summary → RunReport", "green", shape="ellipse", head=False, bold_all=True)
    p.edge("start", "plan", out="b", inn="t")
    p.edge("plan", "guard", out="b", inn="t")
    p.edge("guard", "act", out="b", inn="t")
    p.edge("act", "obs", out="b", inn="t")
    p.edge("obs", "fin", out="b", inn="t")
    p.edge("fin", "end", out="b", inn="t", label="yes")
    p.edge("fin", "plan", out="l", inn="l", points=[(68, 825), (68, 325)], label="no → loop", label_pos=0.3)

    p.panel("B", 530, 136, 600, 790, "RulePlanner — DECISION TABLE  (planner.py)")
    p.box("th0", 550, 186, 40, 34, "#", "dark", size=11, head=False, bold_all=True)
    p.box("th1", 595, 186, 285, 34, "If the state is …", "dark", size=11, head=False, bold_all=True)
    p.box("th2", 885, 186, 225, 34, "… the next action is", "dark", size=11, head=False, bold_all=True)
    rows = [
        ("no label the detector knows for the request (unresolved nouns)", "describe_scene (VLM, whole image) → finish"),
        ("no detection attempted yet", "detect (default conf 0.25)"),
        ("0 detections", "lower conf → detect_tiled (large image) → describe_scene → finish"),
        ("detections found, nothing selected yet", "select_objects (tracker ids + top-k)"),
        ("selected objects pending AND VLM budget left", "describe_object(i) — one object per step"),
        ("unresolved nouns remain, scene not yet asked", "describe_scene"),
        ("otherwise", "finish (compose summary)"),
    ]
    for n, (cond, act) in enumerate(rows):
        y = 226 + n * 72
        p.box(f"r{n}a", 550, y, 40, 64, str(n + 1), "gray", size=12, head=False, bold_all=True)
        p.box(f"r{n}b", 595, y, 285, 64, cond, "white", size=11, head=False)
        p.box(f"r{n}c", 885, y, 225, 64, act, "orange", size=11, head=False)
    p.box("llm", 550, 735, 560, 170, "LlmPlanner  (constrained choice — a flaky model cannot break the loop)\n"
          "• legal_actions(state) is generated by the program, in order of preference\n"
          "• the language model only picks an INDEX from that list\n"
          "• invalid / out-of-range reply → option 0\n"
          "• only ONE legal action → the model is not called at all", "purple", size=12, align="left")

    p.panel("C", 1150, 136, 510, 790, "REFLECTION  &  GUARD RAILS")
    ladder = [
        ("l1", "1 · detect at default confidence (0.25)", "found → select_objects", "green"),
        ("l2", "2 · lower confidence to 0.10", "found → select_objects", "yellow"),
        ("l3", "3 · tiled detection (image > 1.25 × 640)", "found → select_objects", "yellow"),
        ("l4", "4 · ask the VLM about the whole image", "answer kept as scene note", "purple"),
        ("l5", "5 · finish gracefully", "'No detector result …' + attempts", "gray"),
    ]
    for n, (i, t1, t2, kind) in enumerate(ladder):
        p.box(i, 1180, 186 + n * 84, 450, 64, f"{t1}\n{t2}", kind, size=11)
        if n:
            p.edge(ladder[n - 1][0], i, out="b", inn="t", label="0 hits" if n < 4 else "still 0")
    p.box("rails", 1180, 620, 450, 285, "GUARD RAILS (all in config / agent.py)\n"
          "• max_steps = 12 — the loop cannot run forever\n"
          "• time_budget_ms — optional wall-clock cap\n"
          "• max_vlm_calls = 6 objects per frame\n"
          "• same action more than 2× → forced finish\n"
          "• unknown tool / wrong args → failed Observation\n"
          "• finish ALWAYS runs → a report always exists\n"
          "• the LLM never executes code or free-form args", "red", size=12, align="left")

    p.panel("D", 40, 946, 1620, 224, "ONE describe_object VISIT  (tools.py) — several short questions about the SAME crop")
    p.box("d1", 70, 1000, 170, 110, "Tight crop\nbox → crop (padding 0)\nsignature = dHash + colour", "yellow", size=11)
    p.box("d2", 270, 996, 170, 118, "memory hit?", "yellow", shape="diamond", head=False, size=11)
    p.box("d3", 480, 996, 170, 118, "VLM budget left?", "red", shape="diamond", head=False, size=11)
    p.box("d4", 690, 1000, 180, 110, "Caption\n“Describe this image\nin one sentence.”", "purple", size=11)
    p.box("d5", 910, 996, 170, 118, "valid caption?\n(≥ 3 words)", "yellow", shape="diamond", head=False, size=11)
    p.box("d6", 1120, 1000, 190, 110, "One question per aspect\ncolor · condition · text …\n(position = geometry)", "purple", size=11)
    p.box("d7", 1350, 1000, 140, 110, "Optional yes/no\n(vlm_verify: OFF)\nsoft flag only", "gray", size=11, dashed=True)
    p.box("d8", 1520, 1000, 110, 110, "Store in\nmemory\n(valid only)", "yellow", size=11)
    p.edge("d1", "d2", out="r", inn="l")
    p.edge("d2", "d3", out="r", inn="l", label="no")
    p.edge("d3", "d4", out="r", inn="l", label="yes")
    p.edge("d4", "d5", out="r", inn="l")
    p.edge("d5", "d6", out="r", inn="l", label="yes")
    p.edge("d6", "d7", out="r", inn="l")
    p.edge("d7", "d8", out="r", inn="l")
    p.edge("d5", "d4", out=(0.5, 1), inn=(0.5, 1), points=[(995, 1135), (780, 1135)], dashed=True, color="#b85450", label="no → explicit prompt once", label_pos=0.5)
    p.text("dn", 70, 1146, 1560, 20, "hit → reuse the stored description (0 VLM calls) · budget exhausted → Observation(ok=False) · the vision encoder runs ONCE per crop (feature cache), each extra question costs prefill + a few tokens", size=11, color="#666666")
    return p


# ====================================================================================== PAGE 3
def page3() -> Page:
    p = Page("p3", "3 · VLM on ONNX Runtime", 1700, 1160)
    banner(p, "SmolVLM-256M on ONNX Runtime — three ONNX sessions + a KV-cache decode loop",
           "vlm/smolvlm_onnx.py · architecture from your config.json: SigLIP-style vision encoder → 64 image tokens → 30-layer decoder (hidden 576, 3 KV heads)")
    legend(p, 104)

    p.panel("A", 40, 136, 1620, 160, "A · PREPARE")
    p.box("a1", 70, 180, 170, 100, "Crop (BGR)\nBGR → RGB (PIL)", "yellow")
    p.box("a2", 270, 180, 250, 100, "Chat template\nuser: <image> + question\nadd_generation_prompt", "purple")
    p.box("a3", 550, 180, 300, 100, "Idefics3Processor (offline)\nimage → 512×512, NO splitting\n64 × <image> placeholder tokens", "purple")
    p.box("a4", 880, 180, 360, 100, "Tensors (numpy)\ninput_ids [1, L≈100] · attention_mask\npixel_values [1,1,3,512,512]\npixel_attention_mask", "gray")
    p.box("a5", 1270, 180, 360, 100, "No network\nHF_HUB_OFFLINE=1 · local_files_only=True\nprocessor + tokenizer read from your folder", "blue")
    for a, b in (("a1", "a2"), ("a2", "a3"), ("a3", "a4")):
        p.edge(a, b, out="r", inn="l")

    p.panel("B", 40, 316, 1620, 310, "B · ENCODE", )
    p.text("B_sub", 200, 320, 1400, 24, "vision encoder runs once per crop; tokens are embedded every step; image features REPLACE the <image> embeddings", size=12, color="#666666")
    p.box("b0", 70, 370, 230, 120, "same pixels as the\nlast call?", "yellow", shape="diamond", head=False)
    p.box("b1", 350, 370, 340, 120, "vision_encoder.onnx (fp32, 357 MB)\npixel_values → image_features\n[64 × 576] · ≈ 1.1 s on CPU\nrun ONLY on a cache miss", "purple")
    p.box("b2", 350, 520, 340, 90, "Feature cache (1 entry) — hit\nblake2b(pixel_values) → reuse features\n6 questions → 2 encoder runs", "yellow")
    p.box("b3", 900, 370, 330, 120, "MERGE\ninputs_embeds[input_ids == 49190]\n= image_features\n64 slots must equal 64 vectors, else VlmError", "orange")
    p.box("b4", 900, 520, 330, 90, "embed_tokens.onnx (int8, 27 MB)\ninput_ids → inputs_embeds [1, L, 576]", "purple")
    p.box("b5", 1290, 370, 340, 120, "merged inputs_embeds\n[1, L, 576]\n→ decoder prefill", "gray")
    p.edge("b0", "b1", out="r", inn="l", label="no")
    p.edge("b0", "b2", out="b", inn="l", points=[(185, 565)], label="yes")
    p.edge("b1", "b3", out="r", inn="l")
    p.edge("b2", "b3", out="r", inn=(0, 0.85), points=[(800, 565), (800, 472)])
    p.edge("b4", "b3", out="t", inn="b")
    p.edge("b3", "b5", out="r", inn="l")
    p.edge("a4", "b0", out="b", inn="t", points=[(1060, 306), (185, 306)], label="pixel_values", label_pos=0.5)

    p.panel("C", 40, 646, 1620, 190, "C · PREFILL")
    p.text("C_sub", 200, 650, 1400, 24, "once per answer · all prompt tokens in parallel · compute-bound", size=12, color="#666666")
    p.box("c1", 70, 696, 380, 120, "decoder_model_merged.onnx (q4, 83 MB)\ninputs_embeds · attention_mask\nposition_ids · past_key_values.* = EMPTY\n[1, 3, 0, 64] per layer per K/V", "purple")
    p.box("c2", 490, 696, 300, 120, "Outputs\nlogits [1, L, 49280]\npresent.0..29.key / .value\n(new K/V for every prompt token)", "purple")
    p.box("c3", 830, 696, 420, 120, "KV cache\n30 layers × (K, V) × 3 KV heads × 64 dim\n≈ 46 KB per token (fp32)\n~100-token prompt ≈ 4.6 MB (GQA: 3 heads, not 9)", "yellow")
    p.box("c4", 1290, 696, 340, 120, "Prefill ≈ 90–115 ms (measured)\nfirst token = argmax(logits[-1])\nno cache → O(t²) recompute\nwith cache → O(t) per step", "gray")
    p.edge("b5", "c1", out="b", inn="t", points=[(1460, 635), (260, 635)], label="embeddings")
    p.edge("c1", "c2", out="r", inn="l")
    p.edge("c2", "c3", out="r", inn="l")
    p.edge("c3", "c4", out="r", inn="l")

    p.panel("D", 40, 856, 1620, 240, "D · DECODE LOOP")
    p.text("D_sub", 200, 860, 1400, 24, "once per generated token · memory-bandwidth-bound · greedy argmax · max_new_tokens 3–40 per short question", size=12, color="#666666")
    p.box("d1", 70, 920, 190, 110, "argmax(logits[-1])\n→ next_id", "purple")
    p.box("d2", 300, 910, 240, 130, "next_id in stop ids?\n{2, 49279, tokenizer eos}", "yellow", shape="diamond", head=False)
    p.box("d3", 590, 920, 180, 110, "embed_tokens\n(ONE token)\n≈ 0.2 ms", "purple")
    p.box("d4", 810, 920, 300, 110, "decoder (with past)\ninputs_embeds [1,1,576] + past K/V\n≈ 12 ms/token (q4); 41 ms fp32", "purple")
    p.box("d5", 1150, 920, 270, 110, "Update state\nattention_mask += 1 column\nposition_ids += 1 · past ← present", "orange")
    p.box("d6", 1460, 920, 170, 110, "batch_decode\nskip special tokens\n→ answer text", "green")
    p.edge("d1", "d2", out="r", inn="l")
    p.edge("d2", "d3", out="r", inn="l", label="no")
    p.edge("d3", "d4", out="r", inn="l")
    p.edge("d4", "d5", out="r", inn="l")
    p.edge("d5", "d1", out=(0.5, 0), inn=(0.5, 0), points=[(1285, 892), (165, 892)], dashed=True, label="next token", label_pos=0.5)
    p.edge("d2", "d6", out=(0.5, 1), inn=(0.5, 1), points=[(420, 1070), (1545, 1070)], label="yes → stop (the stop token is not emitted)", label_pos=0.5)
    p.edge("c4", "d1", out=(0.5, 1), inn=(0.2, 0), points=[(1460, 835), (1460, 845), (108, 845)], dashed=True, color="#888888", label="first token", label_pos=0.5)
    p.text("foot", 40, 1112, 1620, 36, "Measured on i7-11850H (CPU EP, ORT 1.23.2), config B = fp32 vision + int8 embed + q4 decoder: load 2.1 s (fp32: 11.7 s) · vision ≈ 1.1 s per crop · prefill ≈ 100 ms · decode ≈ 12 ms/token (fp32: 41 ms)", size=11, color="#555555")
    return p


# ====================================================================================== PAGE 4
def page4() -> Page:
    p = Page("p4", "4 · Edge Deployment", 1700, 1130)
    banner(p, "Edge-AI Deployment — split-compute design, device tiers and optimisation levers",
           "hot path (detector) is lean and portable; cold path (VLM + agent) is invoked rarely and budgeted · status tags say what is measured vs planned")
    legend(p, 104)

    p.panel("S", 40, 136, 1620, 350, "SPLIT-COMPUTE ARCHITECTURE")
    p.panel("SH", 60, 176, 740, 290, "HOT PATH · every frame · C++ (cpp/)", "teal")
    p.box("cam", 80, 226, 150, 90, "Camera / frame", "blue")
    p.box("det", 260, 226, 250, 90, "edgevlm_detect (C++17)\nOrtYoloDetector : IDetector\nletterbox · decode · NMS", "teal")
    p.box("json", 540, 226, 240, 90, "JSON on stdout\nclass_id · score · bbox\ntimings pre / infer / post", "gray")
    p.box("seam", 260, 346, 250, 100, "IDetector seam\nvendor-SDK runner on an automotive\nSoC = one more subclass\n(NOT in this repo)", "teal", dashed=True)
    p.box("ctest", 540, 346, 240, 100, "C++ logic tests — compiled, pass\nletterbox · both layouts\nNMS · parity with Python", "green")
    p.panel("SC", 830, 176, 800, 290, "COLD PATH · only selected crops · Python", "purple")
    p.box("adapt", 850, 226, 220, 90, "CppCliDetector (Python)\nsubprocess + JSON\nAdapter pattern", "yellow")
    p.box("ag", 1100, 226, 230, 90, "PerceptionAgent\ntop-k · budgets · memory\nreflection ladder", "orange")
    p.box("vlm", 1360, 226, 250, 90, "SmolVLM-256M (ONNX)\n3 sessions · KV loop\nfeature cache", "purple")
    p.box("why", 850, 346, 230, 100, "Why VLM stays in Python\ntokenizer + idefics3 image\nprocessor are costly to port", "gray")
    p.box("up", 1110, 346, 240, 100, "Upgrade path\nserver mode · shared library\ninstead of process-per-call", "red")
    p.box("rep", 1380, 346, 230, 100, "RunReport\nJSON · trace · metrics", "blue")
    p.edge("cam", "det", out="r", inn="l")
    p.edge("det", "json", out="r", inn="l")
    p.edge("json", "adapt", out="r", inn="l", label="stdout")
    p.edge("adapt", "ag", out="r", inn="l")
    p.edge("ag", "vlm", out="r", inn="l", label="crops")
    p.edge("vlm", "rep", out="b", inn="t")

    p.panel("T", 40, 506, 1620, 300, "DEVICE TIERS — same code, different config (configs/default.yaml · tiny_device.yaml)")
    tiers = [
        ("t1", "MEASURED", "good", "Dev laptop · i7-11850H CPU",
         "provider: CPUExecutionProvider\nVLM: fp32 vision + int8 embed + q4 decoder\nload 2.1 s · decode 11.7 ms/token\nvision ≈ 1.1 s per crop"),
        ("t2", "PLANNED", "mid", "Raspberry Pi / ARM SBC",
         "CPU provider, 2–4 threads\nconfigs/tiny_device.yaml\ndetector: C++ binary + INT8\nto measure: RSS, thermals, latency"),
        ("t3", "PLANNED", "mid", "Jetson-class (CUDA)",
         "providers: TensorRT → CUDA → CPU\nfp16 vision encoder becomes viable\nengine cache · static shapes\nto measure: ms per stage, power"),
        ("t4", "CONCEPT", "gray", "Automotive SoC (vendor runtime)",
         "model compiled offline by vendor tools\nIDetector subclass wraps the runner\ndeterministic planner + hard budgets\nnot part of this repo"),
    ]
    for n, (i, tag, tag_kind, head, body) in enumerate(tiers):
        x = 70 + n * 390
        p.box(i + "t", x, 556, 360, 32, tag, tag_kind, size=12, head=False, bold_all=True)
        p.box(i, x, 592, 360, 196, head + "\n" + body, "white", size=13)

    p.panel("L", 40, 826, 1620, 270, "OPTIMISATION LEVERS — each backed by a measurement (docs/BENCHMARKS.md)")
    levers = [
        ("Mixed precision per part", "load 11.7 → 2.1 s\ndecode 41.4 → 11.7 ms/token\nsame answers", "green"),
        ("Vision-feature cache", "6 questions → 2 encoder runs\n(vision ≈ 1.1 s each)", "green"),
        ("Fewer VLM calls", "top-k · tracker · memory\nsynthetic video: 80 % saved\nreal video: still to measure", "yellow"),
        ("Tight crops (padding 0)", "cleaner captions on real\nstreet photos than 0.15", "green"),
        ("Check the target provider", "int8 vision: ConvInteger ✘\nfp16 vision: init error ✘\nbnb4 decode: 75 ms/token", "red"),
        ("Threads · providers · graph", "tiny_device.yaml: 2 threads\nJetson: TensorRT / CUDA\nORT_ENABLE_ALL", "gray"),
    ]
    for n, (head, body, kind) in enumerate(levers):
        p.box(f"lv{n}", 70 + n * 264, 876, 240, 190, head + "\n" + body, kind, size=13)
    return p


# ====================================================================================== PAGE 5
def page5() -> Page:
    p = Page("p5", "5 · Approach Comparison", 1700, 1110)
    banner(p, "Comparable chart — four ways to answer “what is in this image?”",
           "Honest ratings: green = strong · yellow = partial · red = weak. Option D is not best at everything; it trades engineering complexity for control, recovery and auditability.")
    cols = [("A", 350, "A · Detector only\n(YOLO)", "gray"), ("B", 680, "B · Whole-image VLM\n(one prompt per image)", "gray"),
            ("C", 1010, "C · Fixed pipeline\n(detector → VLM on EVERY box)", "gray"), ("D", 1340, "D · THIS PROJECT\n(agentic: detector + budgeted VLM)", "orange")]
    p.box("h0", 40, 120, 300, 70, "Criterion", "dark", size=14, head=False, bold_all=True)
    for k, x, t, kind in cols:
        p.box(f"h{k}", x, 120, 320, 70, t, kind if k == "D" else "dark", size=13, head=True)
    G, M, B = "good", "mid", "bad"
    rows = [
        ("Gives object locations (boxes)", [(G, "✔ Yes — box, class, score"), (B, "✘ No — free text only"), (G, "✔ Yes"), (G, "✔ Yes, plus position words computed from the box (free)")]),
        ("Describes attributes (colour, condition…)", [(B, "✘ Class label only"), (M, "◐ Whole-scene caption; per-object detail is weak"), (G, "✔ Per-object answers"), (G, "✔ Per-object, only the aspects the user asked for")]),
        ("Objects outside the detector vocabulary", [(B, "✘ Cannot see them"), (G, "✔ Can answer about anything (no box)"), (B, "✘ Same as A"), (M, "◐ Falls back to a whole-image VLM question (text, no box)")]),
        ("Latency per request (CPU, measured)", [(G, "✔ Lowest — detector only (YOLOX-tiny ≈ 18–22 ms measured)"), (M, "◐ One VLM call: vision ≈ 1.1 s + tokens ≈ 1.3–1.9 s"), (B, "✘ N objects × ≈ 1.2–1.5 s: grows with the scene"), (M, "◐ Detector + k objects × ≈ 1.2–1.5 s; k is capped")]),
        ("Control over VLM cost", [(G, "✔ No VLM at all"), (B, "✘ No knobs: whole image every time"), (B, "✘ Every box costs a VLM visit"), (G, "✔ top-k · call budget · memory · tracker · time budget")]),
        ("Recovers when nothing is found", [(B, "✘ Returns an empty list"), (M, "◐ Always answers — may hallucinate"), (B, "✘ Returns an empty list"), (G, "✔ lower conf → tiled → VLM scene → graceful finish")]),
        ("Explainability / audit trail", [(M, "◐ Scores and boxes"), (B, "✘ Opaque text"), (M, "◐ Boxes + answers, no decisions"), (G, "✔ Full agent trace: step, thought, observation, ms")]),
        ("Edge fit (memory / compute)", [(G, "✔ Small model"), (B, "✘ VLM always loaded and always run"), (B, "✘ VLM run repeatedly"), (M, "◐ VLM loaded (≈ 0.47 GB, config B) but called rarely")]),
        ("Engineering complexity", [(G, "✔ Low"), (G, "✔ Low"), (M, "◐ Medium"), (B, "✘ Highest — more parts to build, test and explain")]),
        ("Testable offline", [(G, "✔ Pure functions + one model"), (M, "◐ Needs the model"), (M, "◐ Needs both models"), (G, "✔ Doubles for logic + real-weights tests (76 passing)")]),
    ]
    for n, (crit, cells) in enumerate(rows):
        y = 200 + n * 70
        p.box(f"c{n}", 40, y, 300, 62, crit, "gray", size=12, head=False, bold_all=True)
        for (k, x, _, _), (kind, txt) in zip(cols, cells):
            p.box(f"c{n}{k}", x, y, 320, 62, txt, kind, size=11, head=False)
    y = 200 + len(rows) * 70
    p.box("bw", 40, y, 300, 78, "Best when …", "dark", size=13, head=False, bold_all=True)
    for (k, x, _, _), txt in zip(cols, ["Fixed classes, hard real-time, no language needed", "One-off questions about a whole picture",
                                        "Few objects, fixed questions, no budget pressure", "Prompt-driven requests on limited compute where auditability and recovery matter"]):
        p.box(f"bw{k}", x, y, 320, 78, txt, "blue" if k != "D" else "orange", size=12, head=False, bold_all=True)
    p.text("note", 40, y + 90, 1620, 36, "Latency figures: this project's measurements on an i7-11850H CPU (docs/BENCHMARKS.md). Detector-only latency: YOLOX-tiny ≈ 18–22 ms per frame on the same CPU (measured; 15 people found in image_1).", size=11, color="#555555")
    return p


# ====================================================================================== PAGE 6
def _bars(p: Page, key: str, x: int, title: str, sub: str, values: list[float], unit: str, vmax: float, note: str) -> None:
    labels = [("A", "A · fp32 / fp32 / fp32", "gray"), ("B", "B · fp32 / int8 / q4  (default)", "green"),
              ("C", "C · fp32 / int8 / int8", "blue"), ("D", "D · fp32 / int8 / bnb4", "red")]
    p.panel(key, x, 120, 520, 400, title)
    p.text(key + "s", x + 20, 150, 480, 22, sub, size=11, color="#666666")
    for n, ((i, lab, kind), v) in enumerate(zip(labels, values)):
        y = 190 + n * 68
        p.text(f"{key}l{n}", x + 14, y, 150, 50, lab, size=11, bold=(i == "B"))
        w = max(8.0, v / vmax * 270)
        p.box(f"{key}b{n}", x + 170, y + 3, w, 44, "", kind, head=False)
        p.text(f"{key}v{n}", x + 170 + w + 6, y + 10, 90, 30, f"{v:g} {unit}", size=12, bold=True, color="#222222")
    p.box(f"{key}n", x + 20, 470, 480, 40, note, "yellow", size=11, head=False)


def page6() -> Page:
    p = Page("p6", "6 · Measured Comparison", 1700, 1160)
    banner(p, "Measured comparison — VLM precision per component (your real SmolVLM-256M files, CPU)",
           "i7-11850H · ORT 1.23.2 CPU provider · warm runs · agent task: 2 objects × 3 questions · docs/BENCHMARKS.md · lower is better in every bar chart")
    _bars(p, "P1", 40, "Model load time", "seconds", [11.7, 2.1, 2.0, 2.3], "s", 12.0, "B loads 5.5× faster than all-fp32")
    _bars(p, "P2", 590, "Decode latency", "milliseconds per generated token", [41.4, 11.7, 19.4, 74.7], "ms", 80.0, "B decodes 3.5× faster; bnb4 (D) is SLOWER than fp32")
    _bars(p, "P3", 1140, "Whole agent run", "milliseconds, 2 objects × 3 questions", [4986, 4479, 5368, 8018], "ms", 8200.0, "only −10 % end-to-end: the 1.1 s vision encoder dominates")

    p.panel("G", 40, 540, 780, 290, "Which ONNX files run on the CPU provider?")
    heads = ["fp32 (\"\")", "_fp16", "_int8", "_q4", "_q4f16", "_bnb4"]
    for j, h in enumerate(heads):
        p.box(f"gh{j}", 170 + j * 105, 590, 100, 34, h, "dark", size=11, head=False, bold_all=True)
    grid = {
        "vision encoder": ["✔", "✘", "✘", "✔", "✘", "✔"],
        "embed tokens": ["✔", "✔", "✔", "✔", "✔", "✔"],
        "decoder (merged)": ["✔", "✔", "✔", "✔", "✔", "✔"],
    }
    for r, (name, vals) in enumerate(grid.items()):
        y = 632 + r * 50
        p.text(f"gr{r}", 60, y, 108, 44, name, size=11, bold=True)
        for j, v in enumerate(vals):
            p.box(f"g{r}{j}", 170 + j * 105, y, 100, 44, v, "good" if v == "✔" else "bad", size=16, head=False, bold_all=True)
    p.text("gnote", 60, 790, 740, 36, "✘ int8 vision: ConvInteger not implemented · fp16 / q4f16 vision: initialisation error · decoder fp16 loads slowly (5.9 s)", size=11, color="#555555")

    p.panel("W", 850, 540, 810, 290, "Where the time goes per object  (image_1: 4 objects, 6.1 s)")
    total = 1532.0
    parts = [("vision encoder", 1020, "purple"), ("prefill ×2", 218, "orange"), ("decode + processor + other", 294, "gray")]
    x = 880
    for n, (name, ms, kind) in enumerate(parts):
        w = ms / total * 740
        p.box(f"w{n}", x, 610, w, 70, f"{ms:g} ms", kind, size=13, head=False, bold_all=True)
        p.text(f"wl{n}", x, 686, max(w, 170), 56, f"{name}\n{ms / total * 100:.0f} %", size=11, bold=True)
        x += w
    p.text("wnote", 870, 740, 770, 84, "≈ 1.5 s per object in total. The vision encoder is two-thirds of it, so the next optimisations are: fewer crops (top-k, memory), a smaller input resolution, or an accelerator provider. “other” is derived (total − vision − prefill), not directly timed.", size=12, color="#333333")

    p.panel("K", 40, 850, 1620, 280, "Takeaways — say these in the interview")
    takes = [
        ("Measure before choosing precision", "B has the best decode (11.7 ms/token) and agent time, and loads 5.5× faster than fp32. All-q4 loaded a bit faster (1.5 s, cold) but its vision encoder was ~2× slower.", "green"),
        ("“The file exists” ≠ “it runs”", "int8 and fp16 vision encoders do not run on the CPU provider: operator coverage decides what is usable.", "red"),
        ("4-bit is not automatically faster", "bnb4 74.7 ms/token vs fp32 41.4; q4 (MatMulNBits) 11.7. Kernel quality matters more than bit-width.", "yellow"),
        ("The bottleneck moves", "After tuning the decoder, the vision encoder (~1.1 s) dominates → reduce calls, resolution, or add an accelerator.", "purple"),
    ]
    for n, (h, t, kind) in enumerate(takes):
        p.box(f"k{n}", 70 + n * 394, 900, 370, 200, f"{h}\n{t}", kind, size=13)
    return p


# ====================================================================================== PAGE 7
def page7() -> Page:
    p = Page("p7", "7 · Role-Fit Map", 1700, 1150)
    banner(p, "What this project proves — and which role it supports",
           "● strong evidence · ◐ partial · ○ gap.  FDE = forward-deployed engineer (edge AI).  Staff MV = staff machine-vision / VLM / perception engineer.")
    heads = [(40, 330, "Project component"), (380, 470, "Skill it demonstrates"), (860, 360, "Evidence (file / doc)"),
             (1230, 190, "FDE · edge AI"), (1430, 230, "Staff MV · VLM")]
    for x, w, t in heads:
        p.box(f"h{x}", x, 120, w, 44, t, "dark", size=12, head=False, bold_all=True)
    rows = [
        ("Agent loop · tools · guard rails", "Reliable agent design, failure recovery, budgets", "agent/agent.py · planner.py · tools.py", "●", "◐", "blue"),
        ("VLM on ONNX Runtime (KV-cache loop)", "Inference internals: prefill/decode, KV cache, EOS handling", "vlm/smolvlm_onnx.py · fake-session tests", "◐", "●", "blue"),
        ("Precision study per component", "Quantisation judgement from measurements", "docs/BENCHMARKS.md · findings 3–4", "●", "●", "blue"),
        ("Detector pipeline + Python/C++ parity", "Pre/post-processing, NMS, layouts, porting with tests", "detection/ · cpp/include/", "◐", "●", "blue"),
        ("C++ runtime (IDetector + ONNX Runtime)", "Edge deployment path in C++ (logic tests pass; binary not built yet)", "cpp/ · cpp/README.md", "◐", "◐", "blue"),
        ("Measure → redesign (7 findings)", "Engineering judgement and honesty about limits", "docs/interview/06", "●", "●", "blue"),
        ("CLI: doctor · describe · run · video · benchmark", "Customer-facing tooling, debuggability, onboarding", "cli.py · README", "●", "◐", "blue"),
        ("Test strategy (doubles + real weights)", "Testing ML systems without flaky tests", "tests/ — 76 passing, real-model tests auto-skip", "◐", "●", "blue"),
        ("Docs · decision log · this diagram set", "Communication, interview-ready explanations", "README · docs/ · blockgram.drawio", "●", "◐", "blue"),
        ("Safety-critical SoC deployment (your job)", "FROM YOUR WORK, NOT THIS REPO — bring it, no confidential details", "résumé · stories in docs/interview/10", "●", "●", "yellow"),
        ("Real detector accuracy + real device numbers", "GAP — close this month", "README step 4 · Pi/Jetson run", "○", "○", "red"),
    ]
    for n, (comp, skill, ev, fde, staff, kind) in enumerate(rows):
        y = 172 + n * 62
        p.box(f"r{n}a", 40, y, 330, 54, comp, kind, size=11, head=False, bold_all=True)
        p.box(f"r{n}b", 380, y, 470, 54, skill, "white", size=11, head=False)
        p.box(f"r{n}c", 860, y, 360, 54, ev, "gray", size=11, head=False)
        for x, w, sym in ((1230, 190, fde), (1430, 230, staff)):
            k = {"●": "good", "◐": "mid", "○": "bad"}[sym]
            p.box(f"r{n}{x}", x, y, w, 54, sym, k, size=22, head=False, bold_all=True)

    p.panel("gap", 40, 868, 800, 250, "GAPS TO CLOSE IN ~4 WEEKS (highest hiring signal first)")
    p.box("gapb", 60, 912, 760, 192, "1 · DONE: real YOLOX-tiny measured (≈ 18–22 ms). Open: INT8 vs FP32 agreement, YOLOX decode in C++\n"
          "2 · Build the C++ binary and benchmark it against Python\n"
          "3 · One real device run (Raspberry Pi or Jetson) with the same table\n"
          "4 · A small public labelled set → accuracy per question type\n"
          "5 · Real-video VLM-call savings number (tracker + memory)\n"
          "6 · Optional: open-vocabulary detector behind the same Detector interface", "red", size=12, align="left", head=False)
    p.panel("story", 860, 868, 800, 250, "HOW TO TELL THE STORY")
    p.box("sf", 880, 912, 370, 192, "Forward-deployed / edge AI\nShip it, support it, make it debuggable.\nLead with: doctor/benchmark tooling, per-device configs, measured trade-offs, honest limits, and your SoC deployment experience.", "orange", size=12)
    p.box("ss", 1270, 912, 370, 192, "Staff machine vision / VLM\nMeasure, decide, generalise.\nLead with: the findings log, KV-cache internals, quantisation analysis, Python/C++ parity, interfaces that survive model swaps.", "purple", size=12)
    return p


# ====================================================================================== PAGE 8
def page8() -> Page:
    p = Page("p8", "8 · OOP & Class Structure", 1700, 1170)
    banner(p, "OOP structure — interfaces, implementations, composition root",
           "Dependency inversion: agent code imports only core/interfaces.py; pipeline/factory.py is the single place that names concrete classes")
    legend(p, 104)
    X = [40 + i * 230 for i in range(7)]
    W = 210
    ifaces = [("Closeable", "close()\n__enter__ / __exit__"), ("Detector", "labels · detect(image, conf, classes)\nwarmup()"),
              ("VLM", "describe(image, prompt, n)\ngenerate_text(prompt, n)"), ("Tool", "name · description\nrun(state, **kw) → Observation"),
              ("Planner", "next_action(state) → Action"), ("GoalParser", "parse(prompt) → Task"),
              ("SelectionPolicy", "select(detections, shape)")]
    p.text("lab1", 700, 128, 600, 22, "ABSTRACT BASE CLASSES  (core/interfaces.py)", size=12, bold=True, color="#1b2533")
    for n, (name, body) in enumerate(ifaces):
        p.box(f"i{n}", X[n], 156, W, 92, f"«abstract» {name}\n{body}", "blue", size=11)
    p.text("lab2", 40, 270, 600, 22, "IMPLEMENTATIONS", size=12, bold=True, color="#1b2533")
    impl = {
        "yolo": (1, 300, 90, "YoloOnnxDetector\nORT + letterbox + decode + NMS", "green", 1),
        "cpp": (1, 402, 90, "CppCliDetector\nsubprocess + JSON (Adapter)", "teal", 1),
        "smol": (2, 300, 90, "SmolVlmOnnx\n3 sessions · KV loop · feature cache", "purple", 2),
        "tools": (3, 300, 192, "Concrete tools (Command)\nDetectTool · DetectTiledTool\nSelectObjectsTool\nDescribeObjectTool\nDescribeSceneTool · FinishTool", "orange", 3),
        "rule": (4, 300, 90, "RulePlanner\nstate machine · legal_actions()", "orange", 4),
        "llmp": (4, 402, 90, "LlmPlanner\nwraps RulePlanner + VLM; picks an index", "orange", 4),
        "rgp": (5, 300, 90, "RuleGoalParser\nregex + LabelResolver", "blue", 5),
        "lgp": (5, 402, 90, "LlmGoalParser\nJSON from LLM, falls back to rules", "blue", 5),
        "pol": (6, 300, 90, "TopKAreaPolicy\nscore × √area · min area · top-k", "yellow", 6),
    }
    for key, (col, y, h, txt, kind, parent) in impl.items():
        p.box(key, X[col], y, W, h, txt, kind, size=11)
        if key in ("cpp", "llmp", "lgp"):  # second box in a column: route through the left gutter, not through the first box
            x, ym = X[col], y + h / 2
            p.edge(key, f"i{parent}", out="l", inn=(0.04, 1), arrow="inherit", dashed=True, width=1.6,
                   points=[(x - 10, ym), (x - 10, 262), (x + 8, 262)])
        else:
            p.edge(key, f"i{parent}", out="t", inn="b", arrow="inherit", dashed=True, width=1.6)
    p.edge("i1", "i0", out="l", inn="r", arrow="inherit", width=1.6)
    p.edge("i2", "i0", out="t", inn="t", arrow="inherit", width=1.6, points=[(X[2] + 105, 140), (X[0] + 105, 140)])

    p.text("lab3", 40, 512, 700, 22, "COLLABORATORS  (composition, not inheritance)", size=12, bold=True, color="#1b2533")
    p.box("agent", 40, 540, 330, 100, "PerceptionAgent\nhas: planner · goal_parser · ToolContext · tools{}\nrun(prompt, image) · run_frame(task, image)\nguard rails: steps · time · repeats", "orange", size=11)
    p.box("ctx", 410, 540, 330, 100, "ToolContext (dataclass, DI)\nconfig · detector · vlm · memory\ntracker · policy · profiler", "yellow", size=11)
    p.box("state", 780, 540, 250, 100, "AgentState\ndetections · selected · descriptions\nsteps · vlm_calls · conf", "orange", size=11)
    p.box("mem", 1070, 540, 200, 100, "ObjectMemory\ndHash + colour signature\nLRU + refresh", "yellow", size=11)
    p.box("trk", 1310, 540, 160, 100, "IouTracker\ngreedy IoU ids", "yellow", size=11)
    p.box("ort", 1510, 540, 150, 100, "OrtSession\nproviders · threads\ndtype cast · timing", "gray", size=11)
    p.edge("agent", "ctx", out="r", inn="l", arrow="diamond", label="has-a")
    p.edge("agent", "state", out=(0.5, 1), inn=(0.2, 1), points=[(205, 662), (830, 662)], label="creates per frame", dashed=True)

    p.box("app", 40, 700, 330, 90, "build_app()  — composition root\nthe ONLY place naming concrete classes\nregistries + config → object graph", "gray", size=11)
    p.box("reg", 410, 700, 330, 90, "Registry  (DETECTORS · VLMS)\n@register('yolo_onnx')\ncreate(name) → unknown name lists valid ones", "gray", size=11)
    p.box("cfg", 780, 700, 250, 90, "AppConfig (pydantic)\nextra='forbid' → typos fail fast\nYAML + overrides", "gray", size=11)
    p.box("prof", 1070, 700, 200, 90, "Profiler\nstage timers · counters\np50 / p95", "gray", size=11)
    p.box("err", 1310, 700, 350, 90, "EdgeVlmError tree\nConfigError · ModelFileError\nDetectorError · VlmError · ToolError", "red", size=11)
    p.edge("app", "reg", out="r", inn="l", label="uses")
    p.edge("app", "agent", out="t", inn="b", label="builds")
    p.edge("reg", "cfg", out="r", inn="l", dashed=True)

    p.panel("cxx", 40, 820, 1620, 160, "C++ SIDE  (cpp/)")
    p.box("cd", 70, 860, 300, 100, "«abstract» IDetector\ndetect(cv::Mat, conf) → vector<Detection>\nlast_timings()", "teal", size=11)
    p.box("co", 410, 860, 330, 100, "OrtYoloDetector final\nOrt::Session (RAII) · reused blob_ buffer\nno per-frame allocation", "teal", size=11)
    p.box("cl", 780, 860, 330, 100, "letterbox.hpp · postprocess.hpp\nheader-only, dependency-free\nunit-tested (compiled, passing)", "green", size=11)
    p.box("cm", 1150, 860, 480, 100, "edgevlm_detect CLI (main.cpp)\nJSON on stdout ⇄ CppCliDetector (Python)\n--bench N → mean / p50 / p95", "teal", size=11)
    p.edge("co", "cd", out="l", inn="r", arrow="inherit", dashed=True, width=1.6)
    p.edge("co", "cl", out="r", inn="l", dashed=True)
    p.edge("cl", "cm", out="r", inn="l", dashed=True)

    p.panel("pat", 40, 1000, 1620, 150, "DESIGN PATTERNS TO NAME (and where)")
    pats = [("Factory + Registry", "build_app · Registry"), ("Strategy", "Planner · SelectionPolicy · GoalParser"), ("Command", "Tool.run(state, **args)"),
            ("Adapter", "CppCliDetector → subprocess + JSON"), ("Dependency injection", "ToolContext · sessions= · processor="), ("Context manager", "Closeable · App")]
    for n, (h, t) in enumerate(pats):
        p.box(f"pt{n}", 70 + n * 260, 1044, 240, 82, f"{h}\n{t}", "white", size=11)
    return p


PAGES = [page1, page2, page3, page4, page5, page6, page7, page8]
