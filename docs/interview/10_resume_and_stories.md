# 10 — Resume bullets & stories (only claims this project supports)

## Safe, verifiable bullets (edit numbers if you re-measure)
* Built an **agentic perception pipeline** (prompt → goal parser → plan/act/observe loop → detector → VLM) in Python with ABC-based interfaces, a plugin registry and typed (pydantic) config; 70+ tests incl. real-weights integration tests.
* Implemented the **SmolVLM-256M inference loop on ONNX Runtime** (vision encoder + embed + merged decoder, KV-cache greedy decoding, image-token merge, multi-source stop handling) with a vision-feature cache that cut encoder runs from 6 to 2 for 6 questions.
* **Benchmarked ONNX precision variants per component** on CPU; mixed fp32/int8/q4 gave **5.5× faster load and 3.5× faster decode** with identical outputs; documented unsupported operators (ConvInteger) and a 4-bit variant that was slower than fp32.
* **Measured VLM failure modes** (JSON prompting, label bias, yes/no verification ≈ chance) and redesigned the interface around short questions, validity checks, retries and a soft verification flag.
* Wrote a **C++17 detector runtime** (ONNX Runtime + OpenCV) with dependency-free letterbox/decode/NMS logic mirrored from Python and unit-tested; a port test caught a real tensor-layout bug.
* Designed **VLM-call reduction**: top-k selection policy, IoU tracker, and crop-signature memory (dHash + colour) with refresh policy.

Do **not** write: “deployed on Ambarella/automotive SoC” for this project, “X% accuracy” (not measured), “real-time” (not measured), or any detector-quality claim until step 4 of the README is done and measured.

## Combining with your professional experience (one coherent story)
> “At work I took perception models from raw sensor data to a safety-constrained automotive SoC (ONNX conversion, INT8, millisecond latency). To show the same engineering applied to
> the VLM era, I built an open project: an agentic detector+VLM system with a measured edge-deployment story — what runs where, what to quantise, what to cache, and what a 256M model can't do.”
Keep employer-specific details out; the project should stand alone.

## STAR stories ready to tell
1. **JSON failure → redesign** (06 Finding 1–2). Emphasise *measure first*.
2. **Quantisation surprise** (06 Finding 3–4). Emphasise *operator coverage* and *per-component* choice.
3. **C++ port bug** (06 Finding 6). Emphasise *test the port*.
4. **Vision cache** (05). Emphasise *reasoning about access pattern* (same pixels, many questions).

## Role mapping
| Role | What to emphasise from this project |
|---|---|
| Forward-deployed / edge-AI engineer | end-to-end ownership, `doctor`/benchmark tooling, per-device config, honest limits, customer-style prompts |
| Staff machine-vision engineer | measured design decisions, architecture & interfaces, Python/C++ parity, quantisation analysis, evaluation plan |

## Before you publish the repo
* Remove local absolute paths from `configs/default.yaml` (use `models/vlm/...`) or document them.
* Do not commit model files or any employer data (the Camera-Blockage images on this machine are **not** used by the project).
* Add 3–4 screenshots/terminal captures: agent trace, benchmark table, annotated image.
* Fill `docs/BENCHMARKS.md` for at least one more device (Pi/Jetson).
