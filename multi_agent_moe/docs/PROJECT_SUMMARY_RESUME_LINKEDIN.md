# On-device Multi-Agent VLM Vision System — from real open-source images to an Amba edge board

**Headline (one line):** Built and benchmarked an on-device, multi-agent vision-language pipeline (YOLOX → sparse router → debating SmolVLM experts → decision with uncertainty) on real COCO images,
with an ONNX-to-flexibin deployment path for an Ambarella CV board — and measured honestly when the multi-agent design helps and when it does not.

## Short description

A staff-level machine-vision / VLM / edge-AI portfolio project. A real detector (YOLOX-tiny) finds objects; a **router** (a system-level mixture of experts) picks which
experts are worth their cost; independent agents (two SmolVLM-256M agents, a pixel-statistics agent, a geometry agent) answer questions about each object and **debate
peer-to-peer** when they disagree; a **moderator** returns the answer *plus* agreement, dissent and a CONTESTED flag. It runs on a CPU under a latency budget with a usage log.
The same ONNX models are prepared for an **Amba CV board** (conversion script, Python flexibin runtime, severity-aware latency policy).
Evaluated on **real COCO val2017 objects** with paired statistics; the result (the debate mixture scored 0.63 vs 0.93 for the best single VLM) exposed a mis-calibrated gate and is reported as found.

## High-level block diagram

![whole project](../docs/diagrams/drawio/10_10_whole_project_on_one_page.png)

```mermaid
flowchart LR
    A[Real open-source images<br/>COCO val2017 + human captions] --> B[YOLOX-tiny detector<br/>ONNX Runtime ~20 ms]
    B --> C[Regions + temporal cache<br/>latency budget]
    C --> D{Router / gate<br/>competence ÷ cost}
    D --> E1[SmolVLM agent A]
    D --> E2[SmolVLM agent B]
    D --> E3[Pixel agent]
    D --> E4[Geometry agent]
    E1 & E2 & E3 & E4 <--> F[Peer debate + moderator<br/>agreement · dissent · CONTESTED]
    F --> G[Decision + usage log]
    G --> H[Evaluation: Wilson CIs, McNemar]
    G --> I[ONNX → flexibin<br/>Amba CV board runtime]
    I --> J[Severity policy<br/>CRITICAL acts on detector]
```

## What was built, and how sure each claim is

| Claim | Status |
|---|---|
| Multi-agent pipeline: router, 4 experts, peer-to-peer debate, moderator, critic, usage log, streaming wrapper | built, 85 tests |
| Real detector (YOLOX-tiny) 18–22 ms/frame on a laptop CPU | **measured** |
| Identical VLM weights loaded once: RAM 1981 → 1201 MB (−39 %), same answers | **measured** |
| q4 decoder 11.7 vs 41.4 ms/token (fp32); load 2.1 s vs 11.7 s | **measured** |
| Real COCO eval (N = 59): best VLM 0.93, all-3 vote 0.97, top-2 + debate 0.63 (p < 0.001), debate vs vote-only p = 0.04 | **measured**, silver-standard labels |
| Amba Python runtime matches the reference VLM on PC ('red.' = 'red.'); the real graph needs a right-padded KV cache | **measured on PC** |
| ONNX → flexibin script, SDK binding names | written, **not run** (no SDK): verify on the board |
| Phone / board latency, power, thermals | **assumed / unknown** until measured |

## Skills this project exercises (and the high-paying roles that ask for them)

| Skill area | Evidence in the project | Search keywords |
|---|---|---|
| Perception / machine vision | YOLOX decode + NMS, OpenCV, robustness tests (dark / fog / blur), crop selection | object detection, computer vision, perception |
| VLM / multimodal | SmolVLM ONNX KV-cache decoding, token-probability confidence, forced-choice probing, position-bias control | VLM, multimodal, vision-language models |
| Agentic AI | multi-agent debate, mixture of experts, contract-net routing, belief revision (log-opinion pooling) | agentic AI, multi-agent systems, MoE |
| Edge / on-device ML | ONNX Runtime, int8 / q4 quantisation, latency budgets, thread scaling, memory profiling, C++17 runtime | edge AI, on-device ML, quantization, ONNX Runtime |
| Deployment to hardware | ONNX → flexibin (CVflow ADK) flow, static shapes, int32 casts, KV-cache layout, DRAM-traffic reasoning | model deployment, embedded, inference optimisation |
| Evaluation rigour | real data, Wilson intervals, exact McNemar, ablations, vote-only baseline, error overlap, calibration | evaluation, benchmarking, calibration |
| Engineering | modular Python (typed config, adapters, tests), observability, a bug found by distrusting a result | Python, C++, pytest, system design |

**Skills to add for the top end of the market** (not claimed by this project): training / fine-tuning a VLM or detector, quantisation-aware training, a learned router
(contextual bandit), TensorRT / TFLite / ExecuTorch on a second platform, a real on-device run with power and thermal numbers, a dataset you annotated yourself.

**Target roles:** Staff Machine Vision Engineer · Staff Perception Engineer · Forward Deployed Engineer (Edge AI) · Multimodal / VLM Engineer · On-device ML Engineer.
Compensation varies widely by company and country: verify on current postings rather than trusting any figure.

---

## Resume bullets (copy and edit)

- Built an on-device multi-agent VLM vision pipeline (YOLOX → sparse router → debating SmolVLM experts) on ONNX Runtime with a latency budget, temporal cache and usage log.
- Evaluated on real COCO images with paired statistics; found the gate trusted a weak expert (debate mixture 0.63 vs best single VLM 0.93) and documented the failure mode and the fix to try.
- Prepared the ONNX → flexibin deployment path and a Python runtime for an Amba CV board; validated against the reference model on PC and found the KV-cache layout the real graph requires.

**ATS keyword line:** Computer Vision, Machine Vision, Perception, Object Detection, VLM, Multimodal, Agentic AI, Multi-Agent Systems, Mixture of Experts, Edge AI, On-Device ML, ONNX Runtime, Quantization, Latency Optimization, Model Deployment, C++, Python, OpenCV, Evaluation, Calibration

*(Optional, only if true: add one line from your own previous-role proof of concept, e.g. latency-critical, severity-based decision making, with your own numbers. None are included here.)*

## LinkedIn post (draft)

> I spent the last weeks building an on-device multi-agent vision-language system, and the most useful result was a failure.
>
> The pipeline: YOLOX detects objects → a router picks which experts are worth their cost → two SmolVLM agents, a pixel agent and a geometry agent answer → when they disagree they debate peer-to-peer → a moderator returns the answer with agreement and a "contested" flag. It runs on a CPU under a latency budget, and I prepared the ONNX → flexibin path for an Ambarella CV board.
>
> On my hand-made test set the mixture looked fine. On real COCO images it did not: best single VLM 0.93 vs the debate mixture 0.63. The gate trusted a pixel agent that is only 0.42 on real scenes. Evaluating on data I did not choose caught it.
>
> Also measured: sharing identical VLM weights cut RAM by 39 %; a q4 decoder is 3.5× faster than fp32; and a port to a static one-token-per-run graph needs a right-padded KV cache, which I found by comparing logits step by step.
>
> Takeaway: report the baseline that embarrasses your design. #EdgeAI #VLM #ComputerVision #MultiAgent #ONNX #MachineLearning

## Naukri project description (short form)

**Title:** On-device Multi-Agent VLM Vision System (Edge AI)
**Description:** Designed and benchmarked a multi-agent vision-language pipeline for edge hardware: YOLOX detector, sparse router, SmolVLM expert agents with peer-to-peer debate and an uncertainty-aware moderator, running on ONNX Runtime under a latency budget. Evaluated on real COCO images with paired statistics; identified and documented a gate-calibration failure. Prepared the ONNX-to-flexibin conversion workflow and a Python runtime for an Amba CV board with a severity-aware latency policy.
**Tech:** Python, C++17, ONNX Runtime, OpenCV, YOLOX, SmolVLM, quantization (int8/q4), pytest, draw.io.
**Role:** Individual project (design, implementation, evaluation, documentation).

## What not to claim

- Not "deployed on the Amba board": the conversion script was written but never run, and no board run was made.
- Not "debate improves accuracy": on real data it did not.
- Not "production-ready on ARM / phone": the measurements are from an x86 laptop CPU; phone numbers are assumptions.
- Labels are a **silver standard** derived from human captions, N = 59: say so.

## Where the full material is

Working project `D:\innovation\FDE_agenticVLM`: `multi_agent_moe/` (code, 85 tests, 12-page draw.io file, PNG diagrams, the PDF guide, concepts, system-design and interview questionnaire) and `amba/`
(Python runtime, 23 tests, ONNX → flexibin script and guide). **Add your repository link here once you push it** (the working copy is not pushed yet).
