# System design interview: an on-device multi-agent VLM vision app (phone / tiny device)

> **The question:** "Design a mobile app that looks through the camera, finds objects, and describes them
> (colour, position, a caption) **entirely on the device**, using a vision-language model. You may use several cooperating agents."

How to use this file: answer it out loud in 35 minutes using the timeline in section 11. Every number is either
**MEASURED** (laptop x86 CPU, this repo), **DERIVED** (arithmetic on measured parts) or **ASSUMED** (must be measured on a phone).
Never blur the three; that discipline is what a staff-level interviewer is testing.

Diagrams: `docs/diagrams/fig10_phone_app_architecture.png`, `fig11_capacity.png`, and draw.io page 8 of `blockgram_multiagent.drawio`.

---

## 1. Clarify before designing (ask these first)

| Question to ask | Why it changes the design | My default assumption |
|---|---|---|
| Live video, or still photos? | Live → budget per frame; stills → budget per request | Both: a cheap live tier + on-demand tiers |
| Must it work offline / is privacy a requirement? | Rules out a cloud VLM as the default | Yes: no image leaves the device |
| What is "describe"? Free text, or fixed attributes? | Fixed attributes (colour, position) are cheap and checkable | Colour, position, short caption |
| Latency expectation for a tap? | Sets the tier design | p95 < 3 s to *first useful answer* (**assumed**) |
| Which phones (RAM, NPU)? | Memory budget and execution provider | Mid-range: 6 GB RAM, ARM CPU, optional NPU |
| Accuracy bar / cost of a wrong answer? | Decides whether to show uncertainty | Wrong colour is annoying, not dangerous → show confidence |

## 2. Requirements

**Functional:** (1) live preview with object boxes; (2) tap an object → description; (3) "analyze" → richer answer with confidence and
an honest "not sure" flag; (4) works offline.

**Non-functional (targets, **assumed**):** first answer p95 < 3 s on a mid-range phone · app peak memory ≲ 1 GB · no sustained thermal
throttling in a 5-minute session · ≤ ~5 % battery per 10 minutes of use · no image leaves the device · graceful behaviour on OOM / low battery.

**Out of scope:** training the models, cloud sync, multi-user.

## 3. Capacity estimation (the part most candidates skip)

### 3.1 Footprint (MEASURED)

| Component | File | Size |
|---|---|---|
| Vision encoder (fp32) | `vision_encoder.onnx` | 357.0 MB |
| Decoder (q4) | `decoder_model_merged_q4.onnx` | 82.6 MB |
| Token embedding (int8) | `embed_tokens_int8.onnx` | 27.1 MB |
| Detector | `yolox_tiny.onnx` | 19.3 MB |
| **Model bundle on disk** | | **≈ 486 MB** |

RAM: the first version loaded the same weights **twice** (one copy per VLM agent): **RSS 1981 MB**. Sharing one loaded model between the
two agents (they differ only in prompt and crop) gave **RSS 1201 MB, identical answers, same latency** (13.2 s vs 13.0 s on the 4-object photo).
That is a 39 % saving from a design decision, not a tuning knob. (This is Python + torch + transformers; a native ORT-mobile app should be lower: **not measured**.)

The vision encoder is 357 MB of 486 MB. The int8 / fp16 / q4f16 vision encoders exist as files but did **not run** on the ONNX Runtime CPU
provider here (ConvInteger not implemented / initialisation error). So "quantise the vision encoder" is the biggest open item: it needs a static
QDQ export or another execution provider (NNAPI / CoreML) and an accuracy check.

### 3.2 Latency (MEASURED on i7-11850H, ORT CPU, 4 threads, warm)

| Piece | Time |
|---|---|
| YOLOX-tiny detector | 20–40 ms per frame |
| Vision encoder (per crop) | 0.6–1.1 s |
| Prefill | 50–110 ms |
| Decode (q4) | 6–12 ms per token |
| **TAP tier** (DERIVED: vision + prefill + ~25 tokens) | **≈ 1.0–1.5 s** per object |
| **DEEP tier** (3 jobs per object + debate), your 3 Venice photos | **8.8 s / 2 objects, 10.8 s / 3 objects, 13.5 s / 4 objects** (≈ 3.4–4.4 s per object) |

### 3.3 Compute and energy proxy (MEASURED)

DEEP tier used **≈ 4 cores for the whole run** (CPU time 34 s / 43 s / 53 s for 8.8 s / 10.8 s / 13.5 s of wall time). On a phone that is
a heat and battery cost, so DEEP must be on demand or while charging, never continuous.

### 3.4 Phone translation (ASSUMED, to be measured)

If a mid-range phone is 2–4× slower than the laptop for this workload: TAP ≈ 2–6 s, DEEP ≈ 7–18 s per object. **Consequence:** every tier
except LIVE must be asynchronous with a progressive UI (boxes first, then colour, then caption). The measurement plan (section 9) replaces these guesses.

## 4. High-level architecture

(Figure 10.) Layers, top to bottom:

1. **UI**: camera preview, tap / analyze, result cards (boxes, caption, confidence, **CONTESTED** badge).
2. **Frame scheduler**: newest frame wins, size-1 queue; fps lowered by thermal state.
3. **Perception service**: YOLOX-tiny, tracker, **temporal cache** (same label + IoU ≥ 0.5 + similar appearance + age < 15 frames).
4. **Agent runtime**: router (gate), experts, moderator, blackboard, FIFO bus, **Deadline** (latency budget).
5. **Model manager**: ONNX Runtime Mobile sessions; weights loaded once and shared; lazy load; unload on memory pressure; warm-up; execution-provider choice.
6. **Platform signals** feed the scheduler and the Deadline: thermal state, battery / charging, memory pressure.
7. **Optional backend**: versioned model bundles, remote config (λ, k, budgets), aggregate telemetry (no images), opt-in cloud fallback.

## 5. The key design decision: three tiers

| Tier | Trigger | Pipeline | Why |
|---|---|---|---|
| **LIVE** | continuous | detector + tracker + cache | 20–40 ms; no VLM, no agents |
| **TAP** | user taps an object | **one** VLM agent + geometry agent | ≈ 1–1.5 s (laptop); cheap and good enough |
| **DEEP** | user presses Analyze, or charging + idle | full mixture + peer debate, ≤ 4 objects | agreement score, dissent, CONTESTED flag, audit transcript |

Why this and not "always run the debate": in my own end-to-end evaluation (N = 42, boxes from the real detector) the best single VLM scored
**0.95**, sparse top-2 voting **0.93**, and sparse top-2 **with** debate **0.93**: the debate did **not** add accuracy. What it adds is an
**explanation, an agreement score and an honest "contested" flag**. That is worth paying for on demand, not on every frame.
Escalation rule: if TAP returns low confidence, or the user taps "are you sure?", offer DEEP.

## 6. Deep dives

### 6.1 Scheduling and deadlines
Camera never blocks (`submit()` returns immediately); a size-1 queue drops the older pending frame (newest wins). The worker runs detector →
cache → agents only on cache *misses*, under a `Deadline`: the router awards only experts that fit the remaining budget; the moderator skips
debate when < 400 ms are left and flags the answer `degraded`; degraded answers are **not** cached, so the next frame retries.
Report **p50 / p95 / max** latency, drop rate, cache hit rate, SLO misses: averages hide the misses that matter.

### 6.2 Memory
Biggest wins in order: share identical weights (measured −39 %) → quantise the vision encoder (open) → lazy-load the VLM only on the first TAP and
unload on memory pressure → cap crops per frame. Open question: ORT's `.ort` format with memory-mapped weights (**verify** for the target ORT version).

### 6.3 Power and thermal
The 4-core burst in DEEP is the issue, not the average. Mechanisms: lower `k`, fewer experts, smaller budget, fewer crops, lower fps when the OS
reports a high thermal status; run DEEP when charging. **Not measured**: needs an on-device power rail or battery-stats run.

### 6.4 Why agents at all? (when to be honest)
Strengths: independent errors (a pixel agent and a VLM fail in different conditions), an input-aware gate (the pixel agent lowers its bid in the dark),
an audit trail. Weakness: two VLM agents share weights, so their errors are correlated (weak diversity); debate quality is bounded by **calibration**
(an over-confident wrong agent wins). So: a different-modality agent adds more than a second prompt of the same model.

### 6.5 Accuracy and failure modes: evidence from your Venice photos (no ground truth: by-eye reading)

| Observation | What happened | Cause | Mitigation |
|---|---|---|---|
| Ferry called a **"bus"** | The crop is 73 × 48 px; the VLM described a bus with flags | too few pixels for a 256M model | minimum-crop-size gate → flag "low resolution", fall back to the detector label |
| Critic picked the wrong caption | `vlm_fast` "…there is a bus…" (score 0.36) beat `vlm_alt` "A boat with a flag on the front" (0.26, correct) | confidence-driven choice, no check against the detector label | penalise captions that contradict the detector class (bus ≠ boat) |
| Gondola colour "blue" on one crop | the box includes a lot of water, so both the pixel agent and the VLM see blue | loose box, not a mask | inner-crop / mask; ask colour of the *object*, not of the box |
| Agents changed their minds | 5 of the 9 colour jobs went to debate (2 + 2 + 1 across the three photos) and 5 agents conceded | evidence in the crop was contaminated (water, low resolution), so the "evidence" agents traded was weak | same as above; log concessions and audit them against labels |

These are the over-confidence and correlated-error failure modes of section 6.4, seen on real data. Say them before the interviewer does.

### 6.6 Privacy and offline
All inference on-device. Telemetry is **aggregate counters only** (latency histograms, degraded / contested rates, OOM counts, model version): never images or captions.
Cloud fallback is opt-in and off by default.

### 6.7 Observability
The repo's usage log (per-expert compute share, load balance, sparsity, messages by type, CPU, RSS) is the on-device metrics layer. Ship histograms, not raw events.
SLO dashboard by device class: p95 TAP latency, degraded rate, contested rate, OOM rate, thermal-throttle rate.

### 6.8 Delivery and rollout
Versioned, checksummed model bundles (≈ 486 MB: delta-update the parts that changed), remote config for λ / k / budgets, canary by device class,
**shadow mode** (run DEEP silently on a sample and compare with TAP to measure agreement), instant rollback via config.

### 6.9 Testing
Offline harness (this repo: stress conditions, end-to-end with the detector, vote-only baseline) · golden transcripts · device-farm soak tests
(5-minute sessions, thermal and memory) · unit tests of the pure maths (belief revision) · fault injection (kill the VLM mid-request, simulate OOM).

## 7. Trade-offs

| Decision | Chosen | Alternative | Why / when to switch |
|---|---|---|---|
| Where to run | on-device | cloud VLM | privacy + offline vs quality; switch to hybrid with opt-in |
| Number of VLM agents | share one set of weights | two copies | RAM is the scarce resource |
| Debate by default | no (on demand) | always | no accuracy gain measured on real data; costs ≈ 4 cores |
| Vision encoder precision | fp32 (works) | int8 / fp16 | smaller but does not run on this provider yet |
| Runtime | ONNX Runtime | TFLite / CoreML / ExecuTorch / llama.cpp | portability; revisit per platform (**verify** current support) |
| Gate | hand-built, input-aware | learned router | need labelled data; start with a contextual bandit |

## 8. What I measured, derived, assumed

| Claim | Status |
|---|---|
| Disk 486 MB, RSS 1981 → 1201 MB, latency pieces, DEEP times, ≈ 4 cores | **MEASURED** (x86 laptop, Python) |
| TAP ≈ 1.0–1.5 s | **DERIVED** from measured parts |
| Phone is 2–4× slower; app budget ≈ 1 GB; 3 s SLO; battery ≤ 5 % / 10 min | **ASSUMED** |
| ORT mobile footprint, NNAPI / CoreML speed-up, thermal and power behaviour | **UNKNOWN** |
| Debate improves accuracy | **NOT SUPPORTED**: real COCO N = 59, debate mixture 0.63 vs best VLM 0.93 (p < 0.001) |

## 9. Measurement plan (what I would do first on a real phone)
1. Build ORT-mobile (or the Android/iOS package), run the same three files, record cold start, TAP p50/p95, peak RSS.
2. Repeat with XNNPACK vs NNAPI / CoreML; record energy with the OS battery stats / a power monitor.
3. 5-minute soak with LIVE + five TAPs: log thermal status and fps.
4. Replace the assumptions in section 3.4 with those numbers; re-decide the tiers.

## 10. Staff-level follow-ups (rehearse; hints first)

1. **RAM is 1.2 GB and the budget is 1 GB: what do you do first?** *Hint: which file is biggest, and what stops you quantising it?* → vision encoder QDQ / EP change, lazy load, unload on pressure.
2. **How do you know TAP is fast enough?** *Hint: p95, device classes, progressive UI.*
3. **Two agents share weights: why does that hurt the mixture?** *Hint: error correlation, Condorcet.*
4. **The detector box includes water and the colour is wrong. Fix?** *Hint: crop vs mask, what question you ask.*
5. **How do you stop an over-confident agent from winning a debate?** *Hint: calibration, ground-truth trust, new evidence.*
6. **How would you A/B test DEEP vs TAP in production without labels?** *Hint: shadow mode, agreement, human audit sample.*
7. **What breaks when the phone is hot?** *Hint: Deadline, k, fps, charging-only tier.*
8. **Why is the cache keyed on label + IoU + appearance + age?** *Hint: each term prevents a specific wrong reuse.*
9. **What would make you move this to the cloud?** *Hint: quality gap, privacy opt-in, connectivity.*

## 11. A 35-minute answer timeline
0–3 clarify · 3–6 requirements and SLOs · 6–12 capacity maths (section 3) · 12–20 architecture + three tiers (sections 4–5) ·
20–30 two deep dives (memory + failure modes with the Venice evidence) · 30–35 trade-offs, measurement plan, what is assumed.

**Do not say:** "production-ready on ARM", "debate improves accuracy", numbers for the phone without the word *assumed*.
