"""Page definitions for blockgram_multiagent.drawio (the multi-agent MoE project). Coordinates are draw.io pixels.

Every number is a measured value (outputs/, docs/) or a fact read from the code/config."""
from __future__ import annotations

from drawio_lib import Page

LEGEND = [("blue", "Input · output"), ("green", "Perception (detector)"), ("purple", "Routing · juror"), ("teal", "Expert agent"),
          ("red", "Debate · moderator"), ("yellow", "Result · state"), ("gray", "Infrastructure · config"), ("orange", "Real-time wrapper")]


def banner(p: Page, title: str, subtitle: str = "") -> None:
    p.box("banner", 40, 20, p.w - 80, 52, title, "dark", size=18, bold_all=True, head=False)
    if subtitle:
        p.text("sub", 40, 76, p.w - 80, 22, subtitle, size=12, color="#555555")


def legend(p: Page, y: int) -> None:
    x = 40
    for n, (kind, label) in enumerate(LEGEND):
        p.box(f"lg{n}", x, y, 18, 18, "", kind, head=False)
        p.text(f"lgt{n}", x + 22, y - 2, 190, 22, label, size=11)
        x += 215


# ====================================================================================== PAGE 1 · COMPLETE BLOCK
def page1() -> Page:
    p = Page("m1", "1 · COMPLETE BLOCK DIAGRAM", 2360, 1420)
    banner(p, "Multi-Agent Mixture of Experts — complete end-to-end block diagram: image → detector → router → debating experts → decision → logs",
           "Python + ONNX Runtime · YOLOX-tiny detector · SmolVLM-256M experts (config B: fp32 vision + int8 embed + q4 decoder) · timings measured on an i7-11850H CPU")
    legend(p, 106)
    X, W = [70, 530, 990, 1450, 1910], 380

    # ---- lane A: perceive (left -> right)
    p.panel("LA", 40, 138, 2280, 190, "STAGE 1 · PERCEIVE  (every frame, hot path)")
    p.box("img", X[0], 182, W, 126, "Image / video frame\nBGR uint8 · JPG · PNG · MP4\nor a camera stream", "blue")
    p.box("det", X[1], 182, W, 126, "Detector (YOLOX-tiny, Apache-2.0)\nONNX Runtime · 416×416 · BGR 0–255\ngrid decode → per-class NMS · ≈ 20 ms", "green")
    p.box("reg", X[2], 182, W, 126, "Region selection\nscore × √(area / image area)\nmin area 0.2 % · top-N · crop each object\n(least important cut first under a budget)", "green")
    p.box("coord", X[3], 182, W, 126, "Coordinator\n1 job per region × aspect\n(color · position · size · caption …)\nwrites the shared Blackboard", "purple")
    p.box("cfg", X[4], 182, W, 126, "Config + Deadline\nconfigs/default.yaml (pydantic)\nlatency_budget_ms · threads\ntop-k · stubbornness · rounds", "gray")
    p.edge("img", "det", out="r", inn="l")
    p.edge("det", "reg", "detections", out="r", inn="l")
    p.edge("reg", "coord", "regions", out="r", inn="l")
    p.edge("cfg", "coord", "", out="l", inn="r", dashed=True)

    # ---- lane B: route + experts (right -> left)
    p.panel("LB", 40, 348, 2280, 300, "STAGE 2 · ROUTE and ANSWER")
    p.text("LBs", 330, 352, 1900, 26, "contract net: CFP → BID → AWARD · independent experts · STANCE messages go peer-to-peer · the flow runs right → left", size=12, color="#666666")
    p.box("rel", X[4], 410, W, 150, "Reliability (online gate learning)\nagreement with the final decision\nnudges each expert's trust\n(circular! needs ground truth in production)", "yellow")
    p.box("router", X[3], 410, W, 150, "Router (the gate)\nscore = competence ÷ (1 + λ·cost)\ninput-aware: pixel lowers its bid in the dark\nmodes: dense · top-k · single · budget-aware", "purple")
    p.panel("EXP", 520, 384, 880, 250, "EXPERTS — independent agents, each with its OWN knowledge")
    p.box("vf", 545, 430, 410, 92, "vlm_fast\nSmolVLM-256M · prompt A · tight crop\nbelief = next-token probabilities", "teal", size=11)
    p.box("va", 965, 430, 410, 92, "vlm_alt\nSmolVLM-256M · prompt B · +10 % crop\nsame weights → weaker diversity", "teal", size=11)
    p.box("px", 545, 534, 410, 84, "pixel\nHSV colour share · quality-aware\n(0 ms; independent error source)", "teal", size=11)
    p.box("ge", 965, 534, 410, 84, "geometry\nexact position / size from the box\n(abstains on colour)", "teal", size=11)
    p.box("mod", X[0], 410, W, 150, "Moderator (Aggregator)\nreads independent opening claims\nopens the DEBATE floor · runs rounds\nconsensus · juror · pooled tie-break", "red")
    p.edge("coord", "router", "REQUEST", out="b", inn="t")
    p.edge("router", "EXP", "AWARD", out="l", inn="r")
    p.edge("router", "rel", "", out="r", inn="l", dashed=True)
    p.edge("vf", "va", "", out=(1.0, 0.5), inn=(0.0, 0.5), color="#b85450", arrow="none", width=3)
    p.edge("vf", "mod", "claims", out=(0.0, 0.3), inn=(1.0, 0.3), color="#b85450")
    p.edge("mod", "px", "DEBATE", out=(1.0, 0.8), inn=(0.0, 0.5), dashed=True, color="#b85450")

    # ---- lane C: decide (left -> right)
    p.panel("LC", 40, 668, 2280, 210, "STAGE 3 · DECIDE")
    p.text("LCs", 330, 672, 1900, 26, "debate protocol — bounded rounds; ends in a DECISION or an honest CONTESTED flag", size=12, color="#666666")
    p.box("c0", X[0], 714, W, 140, "Cheap path\nagree ≥ 0.6 and mean conf ≥ 0.45\n→ DECIDE, no debate\n(time left < 400 ms → DECIDE + 'degraded')", "green")
    p.box("c1", X[1], 714, W, 140, "ROUND 1 · open the floor\neach agent assesses the candidates\nwith its OWN knowledge → STANCE to peers\n→ HOLD or CONCEDE", "red")
    p.box("c2", X[2], 714, W, 140, "ROUND 2 · second look\nnew evidence: inner 70 % of the crop,\noptions in REVERSED order\n(cancels position bias)", "red")
    p.box("c3", X[3], 714, W, 140, "JUROR\nstalemate → bring in ONE extra expert\nfor a final round", "purple")
    p.box("c4", X[4], 714, W, 140, "Pool final beliefs\nmargin < 0.25 → flag CONTESTED\n(do not pretend certainty)", "red")
    p.edge("mod", "c0", "", out="b", inn="t")
    p.edge("c0", "c1", "no consensus", out="r", inn="l")
    p.edge("c1", "c2", "still split", out="r", inn="l")
    p.edge("c2", "c3", "stalemate", out="r", inn="l")
    p.edge("c3", "c4", "still split", out="r", inn="l")

    # ---- lane D: output & observability (right -> left)
    p.panel("LD", 40, 898, 2280, 200, "STAGE 4 · OUTPUT and OBSERVABILITY")
    p.text("LDs", 480, 902, 1700, 26, "the flow runs right → left", size=12, color="#666666")
    p.box("dec", X[4], 944, W, 134, "DECISION\nvalue · confidence · agreement\nsupport · dissent · rounds\ncontested · degraded · converted", "yellow")
    p.box("critic", X[3], 944, W, 134, "Critic (caption job)\npicks the caption with the best\nconfidence × validity; contradiction\nwith the fused colour → ×0.4", "orange")
    p.box("rep", X[2], 944, W, 134, "Report\nJSON per region + annotated image\n(boxes, labels, attributes)", "blue")
    p.box("tr", X[1], 944, W, 134, "Transcript + Mermaid sequence\nevery message of every job\n(CFP BID AWARD INFORM DEBATE STANCE POSITION)", "blue")
    p.box("use", X[0], 944, W, 134, "Usage log (the MoE meter)\nper-expert compute share · load balance\nsparsity · saving vs dense · CPU/RSS\nJSONL + Markdown + running CSV", "blue")
    p.edge("c4", "dec", "", out="b", inn="t")
    p.edge("dec", "critic", "", out="l", inn="r")
    p.edge("critic", "rep", "", out="l", inn="r")
    p.edge("rep", "tr", "", out="l", inn="r")
    p.edge("tr", "use", "", out="l", inn="r")

    # ---- lane E: real-time wrapper
    p.panel("LE", 40, 1118, 2280, 230, "REAL-TIME WRAPPER  (python -m mamoe stream · tiny-CPU emulation with --cpus 2 --threads 2)")
    p.box("cam", X[0], 1164, W, 160, "Camera at a fixed fps\nsubmit() never blocks\n(the camera cannot wait)", "orange")
    p.box("q", X[1], 1164, W, 160, "Queue of size 1 · NEWEST FRAME WINS\nan older pending frame is DROPPED\n(latency matters more than completeness)", "orange")
    p.box("cache", X[2], 1164, W, 160, "Detector + Temporal cache\nreuse answers: same label · IoU ≥ 0.5 ·\nsimilar appearance · age < 15 frames\ndegraded answers are NOT cached (retry)", "orange")
    p.box("mix", X[3], 1164, W, 160, "Mixture under a Deadline\nrouter → experts → debate, only on cache MISSES\nvision encoder ≈ 0.6–1.1 s per crop dominates\n→ cap crops · cache · budget", "red")
    p.box("met", X[4], 1164, W, 160, "Stream metrics\nlatency p50 / p95 / max · drop rate\ncache hit rate · SLO misses\ncores busy · RSS", "gray")
    p.edge("cam", "q", "", out="r", inn="l")
    p.edge("q", "cache", "", out="r", inn="l")
    p.edge("cache", "mix", "miss", out="r", inn="l")
    p.edge("mix", "met", "", out="r", inn="l")
    p.text("note", 40, 1366, 2280, 24, "Honest limits: N = 42 evaluation items (differences of 1–2 items are noise) · replaying stills is the BEST case for the cache · "
           "pinning to 2 CPUs is an emulation, not an ARM / NPU device.", size=11, color="#b85450")
    return p


# ====================================================================================== PAGE 2 · SEQUENCE
def page2() -> Page:
    p = Page("m2", "2 · Debate sequence (real run)", 1700, 1130)
    banner(p, "One debate, message by message — job 4:color (the red car), a real run",
           "python -m mamoe run --image image_2.jpg --detect · pixel conceded to vlm_fast · the pixel agent's opening claim is inferred from its stance")
    cols = [("coordinator", 190, "purple"), ("router", 470, "purple"), ("pixel", 780, "teal"), ("vlm_fast", 1090, "teal"), ("moderator", 1450, "red")]
    for n, x, k in cols:
        p.box(f"h_{n}", x - 90, 116, 180, 44, n, k, size=14, bold_all=True, head=False)
        p.box(f"life_{n}", x - 3, 164, 6, 930, "", "gray", head=False)
    X = {n: x for n, x, _ in cols}
    steps = [
        ("coordinator", "router", "REQUEST  route job 4:color", "#444444"),
        ("router", "pixel", "CFP  who can answer?", "#9673a6"),
        ("router", "vlm_fast", "CFP  who can answer?", "#9673a6"),
        ("pixel", "router", "BID  competence 0.85 · ≈ 5 ms", "#0e8088"),
        ("vlm_fast", "router", "BID  competence 0.70 · ≈ 600 ms", "#0e8088"),
        ("router", "moderator", "EXPECT  {pixel, vlm_fast} + trust weights", "#9673a6"),
        ("router", "pixel", "AWARD", "#9673a6"),
        ("router", "vlm_fast", "AWARD", "#9673a6"),
        ("pixel", "moderator", "INFORM  opening claim 'blue'  (pixel share red 24 % · blue 28 %)", "#0e8088"),
        ("vlm_fast", "moderator", "INFORM  opening claim 'red'", "#0e8088"),
        ("moderator", "pixel", "DEBATE  no consensus → candidates [red, blue]", "#b85450"),
        ("moderator", "vlm_fast", "DEBATE  candidates [red, blue]", "#b85450"),
        ("pixel", "vlm_fast", "STANCE  'I lean blue'  (red 0.46 · blue 0.54)", "#0e8088"),
        ("vlm_fast", "pixel", "STANCE  'I lean red'  (red 0.88 · blue 0.12)", "#0e8088"),
        ("pixel", "moderator", "POSITION  CONCEDE blue → red  (0.57)", "#0e8088"),
        ("vlm_fast", "moderator", "POSITION  HOLD red  (0.80)", "#0e8088"),
        ("moderator", "coordinator", "DECISION  red · agreement 1.00 · confidence 0.68 · rounds 1 · converted [pixel]", "#82b366"),
    ]
    y = 205
    for i, (a, b, text, col) in enumerate(steps):
        p.add(f"a{i}", X[a] - 2, y - 2, 4, 4, "", "white", shape="text", head=False)
        p.add(f"b{i}", X[b] - 2, y - 2, 4, 4, "", "white", shape="text", head=False)
        p.edge(f"a{i}", f"b{i}", f"{i + 1}. {text}", color=col, out=("r" if X[b] > X[a] else "l"), inn=("l" if X[b] > X[a] else "r"), width=2.2)
        y += 52
    return p


# ====================================================================================== PAGE 3 · MODERATOR FLOW
def page3() -> Page:
    p = Page("m3", "3 · Moderator decision flow", 1700, 1000)
    banner(p, "The moderator's decision flow — cheap path first, bounded rounds, honest uncertainty at the end",
           "mamoe/agents/aggregator.py · thresholds from configs/default.yaml: accept_agreement 0.6 · min_confidence 0.45 · max_debate_rounds 2 · min_debate_budget_ms 400")
    p.box("open", 40, 180, 170, 100, "Opening claims\narrive\n(independent)", "gray")
    p.add("d1", 250, 150, 270, 160, "agreement ≥ 0.6 and\nmean confidence ≥ 0.45 ?", "yellow", shape="diamond", size=12, head=False)
    p.add("d2", 580, 150, 250, 160, "time left\n≥ 400 ms ?", "yellow", shape="diamond", size=12, head=False)
    p.box("r1", 890, 180, 270, 100, "ROUND 1\nopen the floor → each agent assesses\nthe candidates with its OWN knowledge\n→ STANCE → HOLD / CONCEDE", "red", size=11)
    p.add("d3", 1230, 150, 270, 160, "all prefer the\nsame candidate ?", "yellow", shape="diamond", size=12, head=False)
    p.box("ok1", 250, 400, 270, 70, "DECIDE (cheap path, no debate)", "green", bold_all=True, head=False)
    p.box("ok2", 580, 400, 250, 70, "DECIDE + flag 'degraded'", "orange", bold_all=True, head=False)
    p.box("ok3", 1230, 400, 270, 70, "DECIDE (converted = who changed mind)", "green", bold_all=True, head=False)
    p.edge("open", "d1", "", out="r", inn="l")
    p.edge("d1", "d2", "no", out="r", inn="l")
    p.edge("d2", "r1", "yes", out="r", inn="l")
    p.edge("r1", "d3", "", out="r", inn="l")
    p.edge("d1", "ok1", "yes", out="b", inn="t", color="#82b366")
    p.edge("d2", "ok2", "no", out="b", inn="t", color="#b85450")
    p.edge("d3", "ok3", "yes", out="b", inn="t", color="#82b366")
    p.box("r2", 1230, 560, 270, 110, "ROUND 2 · second look\nnew evidence: inner 70 % of the crop,\noptions in REVERSED order\n(cancels position bias)", "red", size=11)
    p.edge("d3", "r2", "", out="r", inn="r", points=[(1560, 230), (1560, 615)])
    p.add("d4", 880, 540, 250, 150, "consensus ?", "yellow", shape="diamond", size=12, head=False)
    p.box("ok4", 880, 770, 250, 70, "DECIDE (rounds = 2)", "green", bold_all=True, head=False)
    p.box("jur", 550, 560, 230, 110, "JUROR\nstalemate → ONE extra expert\njoins for a final round", "purple", size=11)
    p.add("d5", 250, 540, 250, 150, "consensus ?", "yellow", shape="diamond", size=12, head=False)
    p.box("ok5", 250, 770, 250, 70, "DECIDE", "green", bold_all=True, head=False)
    p.box("pool", 40, 880, 330, 70, "Pool all final beliefs → pick the best", "gray", bold_all=True, head=False)
    p.box("cont", 440, 880, 420, 70, "margin < 0.25 → flag CONTESTED\n(do not pretend certainty)", "red", bold_all=True, head=False)
    p.edge("r2", "d4", "", out="l", inn="r")
    p.edge("d4", "ok4", "yes", out="b", inn="t", color="#82b366")
    p.edge("d4", "jur", "no", out="l", inn="r", color="#b85450")
    p.edge("jur", "d5", "", out="l", inn="r")
    p.edge("d5", "ok5", "yes", out="b", inn="t", color="#82b366")
    p.edge("d5", "pool", "no", out="l", inn="t", color="#b85450", points=[(205, 615)])
    p.edge("pool", "cont", "", out="r", inn="l")
    p.text("foot", 900, 880, 760, 80, "Every DECIDE reports: value · confidence · agreement · support · dissent · rounds · contested · degraded · converted.\n"
           "A system that can say “I am not sure” is deployable.", size=12, color="#b85450")
    return p


# ====================================================================================== PAGE 4 · GATE + MATHS
def page4() -> Page:
    p = Page("m4", "4 · Gate and belief-revision maths", 1700, 980)
    banner(p, "The two formulas to know cold: the gate (who answers) and the belief revision (who concedes)",
           "mamoe/agents/router.py · mamoe/beliefs.py — pure functions, unit-tested without any model")
    p.panel("G", 40, 116, 1620, 340, "A · THE GATE  (sparse mixture of experts at system level)")
    p.box("gf", 70, 160, 1560, 70, "gate score = trusted_competence ÷ (1 + λ · cost in seconds) · λ = 0.3 · top-k = 2\n"
          "pixel trusted competence = 0.85 × (0.1 + 0.9 × image quality) · VLM competence 0.70 · prior cost 600 ms", "purple", bold_all=True, head=False)
    p.box("g1", 70, 250, 760, 180, "WELL-LIT scene (image quality 1.00)\nvlm_fast 0.59 · vlm_alt 0.59 · pixel 0.85 · geometry 0.00\n→ SELECTED: pixel + one VLM\n\n"
          "cheap and competent first; the second slot is the best VLM.", "green")
    p.box("g2", 870, 250, 760, 180, "DARK scene (image quality 0.00)\nvlm_fast 0.59 · vlm_alt 0.59 · pixel 0.09 · geometry 0.00\n→ SELECTED: vlm_fast + vlm_alt\n\n"
          "the pixel agent LOWERS ITS OWN BID when it is out of distribution;\na gate that ignores the input cannot know that.", "red")
    p.panel("B", 40, 476, 1620, 460, "B · BELIEF REVISION  (log-opinion pooling · Friedkin–Johnsen / DeGroot opinion dynamics)")
    p.box("bf", 70, 520, 1560, 70, "b'ᵢ(v) ∝ Πⱼ bⱼ(v)^eᵢⱼ  with  eᵢᵢ = σ + (1 − σ)·wᵢ  and  eᵢⱼ = (1 − σ)·wⱼ\n"
          "σ = stubbornness (0 listens fully · 1 never changes its mind) · w = normalised trust · floor 0.02 so nobody is 100 % sure", "red", bold_all=True, head=False)
    p.box("b1", 70, 610, 500, 300, "Real example (red car)\npixel believes red 0.46 · blue 0.54\nvlm_fast believes red 0.88 · blue 0.12\ntrust pixel 0.85 · vlm 0.70 · σ = 0.5\n\n"
          "pixel after hearing vlm_fast:\nred 0.58 · blue 0.42 → CONCEDES\nvlm_fast after: red 0.80 → HOLDS\n(logged: 0.57 and 0.80)", "yellow", size=12)
    p.box("b2", 600, 610, 500, 300, "Why geometric (product) pooling?\nit acts like an AND: a confident 'no' from\none agent keeps an option unlikely (veto).\nA linear average forgives one outlier.\n\n"
          "It is Bayes with INDEPENDENT evidence —\nexactly the assumption that fails when\nagents share a failure mode (same weights,\nsame training data).", "blue", size=12)
    p.box("b3", 1130, 610, 500, 300, "FAILURE MODE: over-confident wrong peer\nI start at 0.70 on the right answer, equal trust:\nσ = 0.5 and the peer says 'wrong' at 0.85+\n→ my posterior on the right answer < 0.5\n→ the CORRECT agent concedes.\n\n"
          "Debate quality is bounded by CALIBRATION.\nFix: calibrate per agent (temperature scaling),\ncap peer influence, require new evidence,\nlearn reliability from ground truth.", "bad", size=12)
    return p


# ====================================================================================== PAGE 5 · REAL-TIME + EDGE
def page5() -> Page:
    p = Page("m5", "5 · Real-time and edge measurements", 1700, 980)
    banner(p, "Real-time and tiny-device engineering — measured on one laptop CPU (i7-11850H, ONNX Runtime 1.23, CPU provider)",
           "mamoe/realtime.py · mamoe/budget.py · scripts/thread_sweep.py — emulating a small CPU by pinning to N logical CPUs is NOT an ARM / NPU device")
    p.panel("T", 40, 116, 1620, 250, "WHERE THE TIME GOES (one crop)")
    p.box("t1", 70, 160, 110, 150, "detector\n≈ 20 ms", "green", size=11)
    p.box("t2", 190, 160, 880, 150, "vision encoder  0.6 – 1.1 s  →  ≈ 90 % of the work\nfp32 (int8 / fp16 / q4f16 vision encoders do NOT run on the CPU provider)", "bad", bold_all=True, head=False)
    p.box("t3", 1080, 160, 230, 150, "prefill\n50–110 ms", "yellow", size=11)
    p.box("t4", 1320, 160, 310, 150, "decode\n6–12 ms / token (q4)\nwarm run", "green", size=11)
    p.text("t5", 70, 316, 1560, 40, "Levers, in order: fewer crops (cap N) → temporal cache → deadline with graceful degradation → 2 threads instead of 8.", size=13, color="#333333")
    p.panel("Q", 40, 386, 780, 300, "THREADS (4-object job)")
    p.box("q1", 70, 430, 720, 240, "1 thread → wall 20.5 s · CPU 20.5 s\n2 threads → wall 11.9 s · CPU 23.6 s\n4 threads → wall 8.2 s · CPU 32.0 s\n8 threads (auto) → wall 6.9 s · CPU 54.0 s\n\n"
          "8 threads = 2.9× faster for 2.7× the CPU (≈ 36 % parallel efficiency, Amdahl)\n→ on a shared device use FEWER threads", "yellow", size=12, align="left")
    p.panel("Z", 860, 386, 800, 300, "QUANTISATION (SmolVLM-256M on the CPU provider)")
    p.box("z1", 890, 430, 740, 240, "fp32 (all) → decode 41.4 ms/token · load 11.7 s\nconfig B (q4 decoder + int8 embed) → decode 11.7 ms/token · load 2.1 s ← chosen\nbnb4 decoder → decode 74.7 ms/token (SLOWER than fp32)\n\n"
          "smaller ≠ faster on CPU: bnb4 was 1.8× slower than fp32.\nConfig B: 3.5× faster decode, 5.6× faster cold start.", "green", size=12, align="left")
    p.panel("S", 40, 706, 1620, 240, "STREAMING DESIGN DECISIONS")
    p.box("s1", 70, 750, 380, 170, "Newest frame wins\nqueue size 1: the pending older\nframe is dropped; the camera\nnever waits. Latency > completeness.", "orange")
    p.box("s2", 470, 750, 380, 170, "Temporal cache\nsame label · IoU ≥ 0.5 · mean-colour\nwithin 30 · age < 15 frames.\nStills + noise = BEST case:\nmeasure on real footage.", "orange")
    p.box("s3", 870, 750, 380, 170, "Deadline + degradation\nrouter only awards experts that fit\nthe remaining budget; debate skipped\nwhen < 400 ms left; answer flagged\n'degraded' and NOT cached.", "red")
    p.box("s4", 1270, 750, 360, 170, "SLO accounting\nreport p50 / p95 / max latency,\ndrops, cache hits, SLO misses, cores\nbusy, RSS. Averages hide the\ndeadline misses that matter.", "gray")
    return p


# ====================================================================================== PAGE 6 · COMPARISON
def page6() -> Page:
    p = Page("m6", "6 · Comparison chart", 1900, 1060)
    banner(p, "Comparison chart — ensemble vs MoE vs Mixture-of-Agents vs debate vs this project",
           "Paper names/years are from memory: verify before quoting (Jacobs 1991 · Shazeer 2017 · Mixtral 2024 · Du 2023 debate · Wang 2024 MoA)")
    heads = ["Approach", "Who combines the answers", "Gate / router learned?", "Do experts talk?", "Cost", "Main risk"]
    xs = [40, 330, 660, 960, 1250, 1450]
    ws = [280, 320, 290, 280, 190, 410]
    rows = [
        ("Ensemble / voting", "vote or average of outputs", "no gate (all run)", "no", "N × model", "correlated errors: N copies ≈ 1 voter"),
        ("Classic MoE (1991)", "gating network weights experts per input", "yes, trained jointly", "no", "all or top-k", "needs joint training data"),
        ("Sparse neural MoE (Mixtral)", "learned router inside a layer", "yes + load-balancing loss", "no (same network)", "top-k of many", "expert collapse · needs training"),
        ("Mixture-of-Agents", "an aggregator LLM synthesises proposals", "no (fixed layers)", "no (read by aggregator)", "layers × LLM calls", "aggregator inherits the proposers' bias"),
        ("Multi-agent debate", "agents revise after seeing each other", "no", "YES, rounds", "rounds × agents", "sycophancy · herding · no gain over voting"),
        ("THIS PROJECT", "peer-to-peer debate + moderator, geometric belief pooling", "hand-built, input-aware, online trust", "YES, STANCE messages", "cheap path first; budgeted", "over-confident agent wins; tiny N"),
    ]
    for j, (h, x, w) in enumerate(zip(heads, xs, ws)):
        p.box(f"h{j}", x, 116, w - 10, 50, h, "dark", size=12, bold_all=True, head=False)
    y = 176
    for i, row in enumerate(rows):
        last = i == len(rows) - 1
        for j, (c, x, w) in enumerate(zip(row, xs, ws)):
            kind = ("yellow" if last else ("blue" if j == 0 else "gray"))
            p.box(f"c{i}_{j}", x, y, w - 10, 100, c, kind, size=11, bold_all=(j == 0), head=False)
        y += 110
    p.panel("honest", 40, 850, 1820, 170, "HONEST POSITIONING  (say this before the interviewer does)")
    p.text("ht", 60, 890, 1780, 120, "• It is a SYSTEM-level mixture of experts with a hand-built gate — NOT a trained neural MoE like Mixtral: same idea of conditional computation, different mechanism.\n"
           "• Measured on REAL COCO images (N = 59, boxes from the real detector): best single VLM 0.93 · all-3 vote 0.97 · top-2 vote-only 0.75 · top-2 + debate 0.63 (the gate trusted a pixel agent that is 0.42 on real scenes) → debate did NOT add accuracy; its value is the explanation, agreement and the contested flag.\n"
           "• The oracle (any expert right) is 0.97 on the real sample: a better combiner has room only if trust is learned from labels, confidence is calibrated and errors stay uncorrelated.", size=12, color="#333333", valign="top")
    return p


# ====================================================================================== PAGE 7 · FAILURE MODES
def page7() -> Page:
    p = Page("m7", "7 · Failure modes", 1800, 1060)
    banner(p, "When multi-agent debate does NOT help — failure mode → how to detect it → what to do",
           "This is the page a staff-level interviewer is fishing for. Every row has evidence or a test in this repository.")
    heads = ["Failure mode", "Mechanism", "How to detect", "Mitigation"]
    xs, ws = [40, 360, 800, 1260], [310, 430, 450, 500]
    rows = [
        ("Correlated errors", "same weights / training data share the mistake; debate reinforces it", "error-overlap matrix · oracle vs best single expert", "add a different-modality expert (pixel statistics, geometry)"),
        ("Over-confident agent wins", "confidence-driven concession rewards the loudest agent", "reliability diagram / ECE · audit 'conceded to a wrong peer'", "calibrate per agent · cap peer influence · learn trust from ground truth"),
        ("Sycophancy / herding", "models drift toward the interlocutor's answer", "inject a confidently-wrong scripted peer; count concessions", "independent opening claims · require NEW evidence to change"),
        ("Position / order bias", "forced-choice prompts favour the first or last option", "swap option order and compare beliefs", "second look with REVERSED order (implemented)"),
        ("Weak majority beats strong expert", "voting counts heads, not quality", "compare against the best single expert", "trust weights · route by competence"),
        ("Cost blow-up", "every round multiplies the inference", "charged-ms in the usage log", "cheap path first · round cap · deadline budget"),
        ("Evaluation illusions", "N = 42, tuned thresholds, state leaks", "held-out conditions · paired tests · replay one item in isolation", "report intervals; found & fixed a stale-cache bug this way"),
    ]
    for j, (h, x, w) in enumerate(zip(heads, xs, ws)):
        p.box(f"h{j}", x, 116, w - 10, 46, h, "dark", size=12, bold_all=True, head=False)
    y = 172
    for i, row in enumerate(rows):
        for j, (c, x, w) in enumerate(zip(row, xs, ws)):
            kind = "red" if j == 0 else ("gray" if j < 3 else "green")
            p.box(f"c{i}_{j}", x, y, w - 10, 100, c, kind, size=11, bold_all=(j == 0), head=False)
        y += 110
    return p


# ====================================================================================== PAGE 8 · PHONE SYSTEM DESIGN
def page8() -> Page:
    p = Page("m8", "8 · Phone app system design", 1900, 1180)
    banner(p, "System design — on-device multi-agent VLM vision app (phone / tiny device): architecture and the three tiers",
           "MEASURED on an x86 laptop CPU: disk 486 MB · RSS 1981 → 1201 MB with shared weights · detector 20–40 ms · DEEP ≈ 3.4–4.4 s per object · phone numbers are ASSUMED until measured")
    legend(p, 106)
    p.panel("PH", 40, 138, 1380, 740, "PHONE — everything runs on-device, offline; no image leaves the device")
    p.box("cam", 70, 190, 400, 100, "Camera preview\nCameraX / AVFoundation", "blue")
    p.box("tap", 510, 190, 400, 100, "Tap · Analyze\nthe user chooses the tier", "blue")
    p.box("res", 950, 190, 440, 100, "Result cards\nboxes · caption · confidence · CONTESTED badge", "blue")
    p.box("sch", 70, 350, 400, 120, "Frame scheduler\nnewest frame wins (queue of 1)\nthermal-aware fps", "orange")
    p.box("per", 510, 350, 400, 120, "Perception service\nYOLOX-tiny · tracker\ntemporal cache (label · IoU · appearance · age)", "green")
    p.box("agt", 950, 350, 440, 120, "Agent runtime\nrouter · experts · moderator · blackboard\nFIFO bus · Deadline budget", "red")
    p.edge("cam", "sch", "frames", out="b", inn="t")
    p.edge("sch", "per", "", out="r", inn="l")
    p.edge("per", "agt", "regions", out="r", inn="l")
    p.edge("agt", "res", "answers", out="t", inn="b")
    p.edge("tap", "per", "tier", out="b", inn="t", color="#9673a6")
    p.box("mm", 70, 540, 1320, 130, "Model manager — ONNX Runtime Mobile sessions\nweights loaded ONCE and shared by both VLM agents (RSS 1981 → 1201 MB, identical answers)\nlazy load · unload on memory pressure · warm-up · execution provider: XNNPACK CPU / NNAPI / CoreML (not yet measured on a phone)", "purple")
    p.edge("per", "mm", "", out="b", inn="t", arrow="open")
    p.edge("agt", "mm", "", out="b", inn="t", arrow="open")
    p.box("bun", 70, 720, 1320, 130, "Model bundle on disk ≈ 486 MB\nYOLOX-tiny 19 MB · vision encoder fp32 357 MB · embed int8 27 MB · decoder q4 83 MB\nbiggest open item: a vision encoder that is smaller AND runs on the target provider (int8 / fp16 did not run on the CPU provider)", "gray")
    p.edge("mm", "bun", "", out="b", inn="t")
    p.panel("SIG", 1450, 138, 410, 340, "PLATFORM SIGNALS")
    p.text("sg", 1470, 190, 370, 220, "• thermal state\n• battery / charging\n• memory pressure\n• camera stalls\n\n→ lower the Deadline budget, fps and k", size=13, valign="top")
    p.edge("sg", "agt", "", out="l", inn="r", dashed=True, color="#d79b00")
    p.panel("BK", 1450, 500, 410, 378, "OPTIONAL BACKEND (nothing here sees an image)")
    p.text("bk", 1470, 552, 370, 300, "• versioned, checksummed model bundles (delta updates)\n• remote config: λ, k, budgets, thresholds\n• aggregate telemetry: latency histograms, degraded / contested / OOM rates\n• opt-in cloud VLM fallback (off by default)\n• canary by device class, shadow-mode DEEP vs TAP, instant rollback", size=12, valign="top")
    p.edge("bk", "bun", "", out="l", inn="r", dashed=True, color="#666666")
    p.panel("TIERS", 40, 900, 1820, 250, "THREE TIERS — the main design decision: do not pay for a debate when a detector is enough")
    p.box("t1", 70, 950, 570, 170, "LIVE · continuous\ndetector + tracker + cache\n20–40 ms per frame (laptop, measured)\nno VLM, no agents", "orange")
    p.box("t2", 670, 950, 570, 170, "TAP · user taps an object\none VLM agent + geometry agent\n≈ 1.0–1.5 s per object (laptop, derived)\nphone ASSUMED 2–4× slower → async, progressive UI", "green")
    p.box("t3", 1270, 950, 570, 170, "DEEP · Analyze, or charging + idle\nfull mixture + peer debate, ≤ 4 objects\n≈ 3.4–4.4 s per object, ≈ 4 cores (measured)\nagreement · dissent · CONTESTED flag · transcript", "red")
    p.edge("t1", "t2", "tap", out="r", inn="l")
    p.edge("t2", "t3", "low confidence / “are you sure?”", out="r", inn="l")
    return p


# ====================================================================================== PAGE 9 · AMBA HARDWARE DEPLOYMENT
def page9() -> Page:
    p = Page("m9", "9 · Amba hardware deployment", 1900, 1180)
    banner(p, "Hardware deployment on an Amba CV board: ONNX → flexibin (build server) → Python runtime (board) → severity-aware decision",
           "amba/ folder · conversion script written but NOT run (no SDK) · host logic validated against the real ONNX model (parity test: 'red.' = 'red.')")
    legend(p, 106)
    p.panel("B1", 40, 138, 1820, 330, "BUILD SERVER (ADK): onnx_to_flexibin.sh — one file, subcommands: check · freeze · calib · config · build · sim · prof-gen · prof-report · collect")
    steps = [("1 · FP32 ONNX\n3 graphs: vision, embed, decoder\n(not the int8 / q4 files)", "blue"), ("2 · Freeze shapes\nstatic dims · int64→int32\nbool→uint8 via Cast", "orange"),
             ("3 · Calibration bins\nreal image + prompt tensors from\nthe ORIGINAL graphs", "teal"), ("4 · Makefile.in\none per model (63 in / 61 out\ngenerated in a loop)", "purple"),
             ("5 · remoteconfig + make cvb\nparser → SGL / layer optimiser (DRA)\n→ VAS → VPU compiler → CV DAG", "red"), ("6 · flexibin + shape json\nvision_encoder · embed_tokens\ndecoder_model_merged", "green")]
    for i, (t, k) in enumerate(steps):
        p.box(f"s{i}", 70 + i * 295, 200, 265, 200, t, k, size=12)
        if i:
            p.edge(f"s{i - 1}", f"s{i}", "", out="r", inn="l")
    p.panel("B2", 40, 488, 1820, 330, "BOARD (CV3-class SoC): amba_vlm Python package — the SDK is imported at run time from sdk.root, never stored in the repository")
    mods = [("config.py + YAML\nsdk.root · binding names\nflexibin paths · geometry · dtypes\nkv_layout · env overrides", "gray"), ("sdk.py\nbootstrap + dynamic import\nconfig-driven calls\nbuffer → numpy view", "purple"),
            ("flexi.py + spec.py\nFlexiBackend interface\ntensor table (index→name/dtype/shape)\nPC ONNX emulator for testing", "teal"), ("pipeline.py  VLMAmbaFwk\ninit → vision → prefill (1 token/run)\n→ greedy decode · KV window", "red"),
            ("severity.py\nclassify · plan · latency model\nCRITICAL: detector now, VLM confirms", "yellow")]
    for i, (t, k) in enumerate(mods):
        p.box(f"m{i}", 70 + i * 355, 550, 325, 220, t, k, size=12)
        if i:
            p.edge(f"m{i - 1}", f"m{i}", "", out="r", inn="l")
    p.edge("s5", "m1", "copy to /mnt/sd/vlm", out="b", inn="t", color="#82b366", dashed=True)
    p.panel("B3", 40, 838, 1820, 300, "FINDINGS THAT SHAPE THE DESIGN (measured or derived; see amba/docs)")
    p.box("f1", 70, 890, 580, 220, "KV layout (MEASURED)\nthe ONNX graph writes the new key at\nindex sum(mask) − 1 → RIGHT-padded cache.\nA left-padded slide (C++ UpdateKv) gives wrong\nanswers: logits differ by 13–27. Verify on the board.", "bad", size=12)
    p.box("f2", 670, 890, 580, 220, "DRAM traffic (DERIVED, fp32)\n60 KV tensors = 11.8 MB read + 11.8 MB written\nper decoder step; an 86-token prompt (one token\nper run) ≈ 1.0 GB read + 1.0 GB written.\nStreaming / partial buffers do not hold the KV cache.", "orange", size=12)
    p.box("f3", 1270, 890, 560, 220, "Parity (MEASURED)\nprompt ids and pixels match the Hugging Face\nprocessor; emulated pipeline answer 'red.' =\nreference VLM. Not proven: the compiled flexibin\n(quantisation, operator support, NPU accuracy).", "good", size=12)
    return p


# ====================================================================================== PAGE 10 · WHOLE PROJECT ON ONE PAGE
def page10() -> Page:
    p = Page("m10", "10 · Whole project on one page", 1900, 1000)
    banner(p, "Real open-source images → debating VLM agents → ONNX → flexibin → Amba board: the whole project on one page",
           "high-level view · numbers are measured on an x86 laptop CPU unless marked ASSUMED · the Amba conversion script is written but not run (no SDK)")
    legend(p, 106)
    cols = [("1 · REAL DATA", "blue", 70, ["COCO val2017 images + boxes\n(open source, no synthetic items)", "colour label from ≥ 2 human captions\n(silver standard, audited by eye)", "59-object sample · exact McNemar\nhuggingface.co is never used"]),
            ("2 · PERCEPTION", "green", 420, ["YOLOX-tiny detector (Apache-2.0)\nONNX Runtime · ≈ 20 ms", "regions: score × √area, top-N crops", "temporal cache · newest-frame-wins\nlatency budget (Deadline)"]),
            ("3 · MULTI-AGENT MoE", "red", 770, ["router (gate): competence ÷ (1 + λ·cost)\ninput-aware, top-k", "experts: SmolVLM-256M ×2 (ONNX, shared\nweights) · pixel · geometry", "peer-to-peer debate → moderator →\nagreement · dissent · CONTESTED flag"]),
            ("4 · EVALUATION", "yellow", 1120, ["best single VLM 0.93 · all-3 vote 0.97\ntop-2 + debate 0.63 (worse!)", "cause: gate trusted a pixel expert that is\n0.42 on real scenes (sky / road in the box)", "usage log: compute, load balance, CPU, RAM"]),
            ("5 · DEPLOY (Amba)", "purple", 1470, ["ONNX → flexibin: one shell script (CVflow\nADK) · static shapes · int32 casts", "Python runtime on the board: 3 flexibins,\none token per run, right-padded KV window", "severity policy: CRITICAL acts on the\ndetector, the VLM only confirms"])]
    for title, kind, x, items in cols:
        p.panel(f"c{x}", x - 20, 138, 345, 600, title)
        for i, t in enumerate(items):
            p.box(f"b{x}_{i}", x, 190 + i * 175, 305, 150, t, kind, size=12)
    for a, b in zip(cols, cols[1:]):
        p.edge(f"b{a[2]}_1", f"b{b[2]}_1", "", out="r", inn="l", width=3)
    p.panel("find", 50, 760, 1800, 200, "WHAT THE PROJECT TAUGHT (the interview story)")
    p.text("ft", 70, 800, 1760, 150, "• Evaluate on data you did not choose: hand-made crops flattered the mixture; real COCO images exposed a gate that trusted a weak expert.\n"
           "• Debate adds an explanation, an agreement score and a CONTESTED flag, not accuracy here: report that, keep the vote-only baseline.\n"
           "• Edge reality: the vision encoder (≈ 1 s per crop) dominates; the one-token-per-run decoder moves ≈ 1 GB of KV through DRAM per 86-token prompt (derived).\n"
           "• A port is only as good as its parity test: the real ONNX graph wants a RIGHT-padded KV cache, not the left-padded slide of the C++ reference.", size=12, color="#333333", valign="top")
    return p


# ====================================================================================== PAGE 11 · SEVERITY POLICY
def page11() -> Page:
    p = Page("m11", "11 · Severity-aware decisions", 1700, 900)
    banner(p, "Latency vs severity: how much of the pipeline an event may use before the system must act",
           "amba/amba_vlm/severity.py · latency numbers are PLACEHOLDERS until measured on the board (python -m amba_vlm plan prints the table)")
    heads = ["Severity", "Budget", "Action", "VLM tokens", "Act now?"]
    rows = [("CRITICAL", "300 ms", "detector only", "0", "YES: the VLM never delays the action"), ("HIGH", "1.5 s", "short VLM answer if it fits, else detector", "≤ 8", "YES: acts on the detector, VLM confirms"),
            ("MEDIUM", "4 s", "VLM answer if it fits", "≤ 24", "no"), ("LOW", "20 s", "full description, may be deferred", "≤ 64", "no")]
    xs, ws = [40, 250, 430, 880, 1040], [200, 170, 440, 150, 620]
    for j, (h, x, w) in enumerate(zip(heads, xs, ws)):
        p.box(f"h{j}", x, 116, w - 8, 44, h, "dark", size=12, bold_all=True, head=False)
    for i, row in enumerate(rows):
        for j, (c, x, w) in enumerate(zip(row, xs, ws)):
            p.box(f"r{i}{j}", x, 170 + i * 62, w - 8, 54, c, ("red" if i == 0 else "orange" if i == 1 else "yellow" if i == 2 else "green") if j == 0 else "gray", size=11, bold_all=(j == 0), head=False)
    p.panel("flow", 40, 440, 1620, 190, "plan(severity): the decision flow")
    steps = ["classify\nhighest severity among\ndetections ≥ min score", "rule\nbudget · action · tokens", "latency model\nvision + prefill (1 run / prompt token)\n+ decode per token", "largest token count\nthat fits the budget", "fits ≥ 3 tokens?\nyes → VLM plan\nno → detector + reason"]
    for i, t in enumerate(steps):
        p.box(f"s{i}", 70 + i * 315, 490, 290, 110, t, "blue" if i < 4 else "yellow", size=11)
        if i:
            p.edge(f"s{i - 1}", f"s{i}", "", out="r", inn="l")
    p.panel("lat", 40, 650, 1620, 210, "WHY THE VLM IS SLOW ON THIS DESIGN (structure measured; board numbers are placeholders)")
    p.text("lt", 60, 690, 1580, 160, "Latency = vision encoder (once per crop)  +  prefill (the static decoder runs ONE token per call, so an ≈ 86-token prompt costs ≈ 86 runs)  +  decode (one run per new token).\n"
           "On the PC: vision ≈ 1.2 s, prefill ≈ 1.5 s, decode ≈ 10 ms / token. So a 300 ms budget can never include the VLM; a 1.5 s budget barely fits a few tokens.\n"
           "The planner learns from every run (exponential moving average) and always says WHY it fell back to the detector.", size=12, color="#333333", valign="top")
    return p


# ====================================================================================== PAGE 12 · KV LAYOUT FINDING
def page12() -> Page:
    p = Page("m12", "12 · KV-cache layout finding", 1700, 960)
    banner(p, "Where do valid tokens sit in the fixed KV window? MEASURED on the real ONNX graph: RIGHT-padded",
           "illustration: window of 8 slots + 1 slot for the current token, 3 tokens already cached · amba/docs/KV_LAYOUT_FINDING.md")
    def window(prefix, y, filled, mask_ones, write_idx, title, kind):
        p.panel(prefix, 40, y, 1620, 270, title)
        for s in range(9):
            x = 90 + s * 168
            is_filled = s in filled
            p.box(f"{prefix}s{s}", x, y + 60, 150, 70, ("token" if is_filled else ("current" if s == write_idx else "empty")) + f"\nslot {s}",
                  kind if is_filled else ("red" if s == write_idx else "gray"), size=11)
            p.box(f"{prefix}m{s}", x, y + 140, 150, 44, f"mask = {1 if s in mask_ones else 0}", "green" if s in mask_ones else "white", size=11, head=False)
    window("R", 138, {0, 1, 2}, {0, 1, 2, 3}, 3, "RIGHT-padded (what the real ONNX graph does): valid tokens first, new key written at index sum(mask) − 1 = 3", "teal")
    window("L", 428, {5, 6, 7}, {5, 6, 7, 8}, 8, "LEFT-padded (the C++ reference's sliding window): newest token last, the window slides one slot per step", "orange")
    p.text("rn", 90, 372, 1500, 40, "update rule:  past ← present[:, :, :max_past, :]   (no slide: the graph already placed the new key)", size=12, color="#0e8088")
    p.text("ln", 90, 662, 1500, 40, "update rule:  past ← present[:, :, 1:, :]   (slide by one; correct ONLY if the flexibin graph was rewritten to this convention)", size=12, color="#b85450")
    p.panel("ev", 40, 720, 1620, 200, "EVIDENCE (same embeddings, fp32 decoder) and what to do on the board")
    p.text("et", 60, 760, 1580, 150, "• batched prefill vs one-token-per-run without padding: logits equal to 4e-5 → the token-by-token design is right.\n"
           "• 256-slot left-padded window: logits differ by 13–27 from step 1 on → wrong answers.   • 256-slot right-padded window: answer 'red.' = reference.\n"
           "• On the board: run the first decoder step and dump present.0.key; a non-zero row at slot 0 means right-padded. One config line: geometry.kv_layout.", size=12, color="#333333", valign="top")
    return p


PAGES = [page1, page2, page3, page4, page5, page6, page7, page8, page9, page10, page11, page12]
