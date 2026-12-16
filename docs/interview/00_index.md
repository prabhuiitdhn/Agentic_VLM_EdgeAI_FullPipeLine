# Interview notes — index

Study order: **00 → 01 → 06 → 05 → 04 → 02 → 03 → 07 → 08 → 09 → 10**.
Everything here is about *this* code: each note names the file you can open and defend.

| # | Note | One-line purpose |
|---|---|---|
| 01 | [Architecture & data flow](01_architecture_and_dataflow.md) | What happens to one request, end to end |
| 02 | [OOP & design patterns](02_oop_and_design_patterns.md) | Why the code is structured this way (SOLID, patterns) |
| 03 | [Detector pipeline](03_detector_pipeline.md) | Letterbox, YOLO decode, NMS, Python/C++ parity |
| 04 | [Agent design](04_agent_design.md) | Planner, tools, reflection, guard rails, memory |
| 05 | [VLM on ONNX Runtime](05_vlm_onnx_generation_loop.md) | 3 sessions, KV cache, prefill vs decode |
| 06 | [Experiments & findings](06_experiments_and_findings.md) | What I measured on the real model and what I changed because of it |
| 07 | [Edge deployment & quantization](07_edge_deployment_and_quantization.md) | Latency/memory levers, what worked and what did not |
| 08 | [C++ runtime](08_cpp_runtime.md) | Why a split runtime, how it is built and tested |
| 09 | [Interview Q&A bank](09_interview_qa.md) | Questions with answers grounded in this project |
| 10 | [Resume bullets & stories](10_resume_and_stories.md) | Claims you can honestly make, and STAR stories |
| 11 | [Questionnaire — 40 questions](11_questionnaire.md) | 5 questions per inference type (detection · VLM · agentic · edge · C++ · system · FDE · Staff) with answer outlines |

Diagrams for every note: [blockgram.drawio](../../blockgram.drawio) (8 pages). Job-search plan: [../career/JOB_SEARCH_PLAN.md](../career/JOB_SEARCH_PLAN.md).

## 60-second pitch (memorise, adapt)

> “I built a prompt-driven perception agent for edge devices. A user says *‘find the cups and describe their condition’*.
> A goal parser maps that to the detector's vocabulary; a small YOLO model on ONNX Runtime finds the objects; an agent loop
> decides what to do next — retry with a lower threshold, tile for small objects, or fall back to the VLM when the detector
> can't name the target — and sends only the top-k crops to a 256M-parameter SmolVLM, which I run myself on ONNX Runtime with a
> KV-cache decode loop. I measured the real model, found it can't follow JSON prompts or verify labels reliably, and redesigned
> around short questions, a vision-feature cache and an object memory. Mixed int8/q4 quantisation cut decode latency 3.5× with
> identical answers. The detector hot path also has a C++ runtime whose pre/post-processing is unit-tested for parity with Python.”

## Honest status (say this before an interviewer finds it)

* VLM path: **verified on real SmolVLM-256M files** (unit tests + 3 integration tests + CLI).
* Detector path: verified with a synthetic ONNX graph and unit tests; **not yet run on a real YOLO model** (none on disk) — step 4 of the README.
* C++: pure-logic parts compiled and tested with MSVC; the ONNX Runtime/OpenCV-linked binary is **written but not built yet** (SDKs not present).
* Ambarella: **not** done. The `IDetector` seam is where it would plug in. Do not claim it for this project.
