# 11 — Interview questionnaire: 5 questions per inference type

**How the 40 questions are organised.** “Inference types” here = the kinds of inference this project performs, plus two role tracks:

| § | Inference type | Where it lives |
|---|---|---|
| A | **Detection inference** (CNN → boxes) | `detection/`, `cpp/` |
| B | **VLM inference** (prefill / KV-cache decode) | `vlm/smolvlm_onnx.py` |
| C | **Agentic inference** (plan → act → observe decisions) | `agent/` |
| D | **Edge / optimised inference** (precision, providers, latency) | `configs/`, `docs/BENCHMARKS.md` |
| E | **C++ runtime inference** | `cpp/` |
| F | **System / production inference** (budgets, memory, observability) | `pipeline/`, `runtime/` |
| G | **Forward-deployed engineer track** (customer-facing scenarios) | whole project |
| H | **Staff-level track** (strategy, trade-offs, influence) | whole project |

**Per question:** *Level* (L1 warm-up · L2 standard · L3 hard) · *Tests* · *Strong answer* (outline, not a script) · *Follow-ups* · *Code/doc anchor*.
Numbers are **measured on this project** (i7-11850H CPU, ORT 1.23.2). If you have not measured something on a new device, say “I'd measure X” — never invent a figure.

**How to practise (30 min/day).** Pick 3 questions → answer aloud in 2 minutes each → open the anchor and check yourself → note one thing you hesitated on → repeat it next day.
**Scoring yourself:** 0 = could not explain · 1 = right idea, no detail · 2 = correct with a concrete example from this project · 3 = correct + trade-off + what you'd measure next.

---

## § A — Detection inference

**A1 · (L1) Walk me through everything between a camera frame and a list of boxes.**
*Tests:* end-to-end understanding of preprocessing → model → postprocessing.
*Strong answer:* letterbox (keep aspect, pad 114, remember scale/pad) → BGR→RGB, /255, NCHW float32 → ONNX Runtime run → decode (layout-dependent) → confidence filter → per-class NMS → undo letterbox and clip to the image → `Detection(label, score, bbox)`. Name where each stage is timed (`det.preprocess`, `ort.detector`, `det.postprocess`).
*Follow-ups:* what is the output shape of YOLOv8 vs v5? where does time go on CPU? *Anchor:* `detection/yolo_onnx.py`, `docs/interview/03`.

**A2 · (L2) Your boxes are correct on square images but shifted on 16:9 images. How do you debug it?**
*Tests:* systematic debugging; knowing the classic bug.
*Strong answer:* suspect letterbox inverse: forgetting `pad_x/pad_y` or dividing by the wrong scale. Reproduce with a synthetic box on a 1280×720 image (scale 0.5, pad_y 140 → expected `(160, 0, 480, 200)` for a model box `(80..240)`), write the test first, check rounding, check clipping. Mention the same test exists in Python and C++.
*Follow-ups:* why is padding value 114 (matches training), what if the model expects stretch resize instead? *Anchor:* `tests/test_yolo_onnx.py::test_non_square_image_maps_back_to_original_pixels`.

**A3 · (L2) How did you support YOLOv5, YOLOv8 and NMS-free exports with one decoder?**
*Tests:* robustness vs. silent failure.
*Strong answer:* normalise the tensor to rows × channels (transpose if channels-first), then infer the layout from the **label count**: `4+nc` ⇒ v8 (no objectness), `5+nc` ⇒ v5 (score = objectness × class), `6` ⇒ end-to-end `[x1,y1,x2,y2,score,class]`. A mismatch raises an error that names `labels_path` — because a wrong class list otherwise yields plausible-looking wrong labels.
*Follow-ups:* what if `nc = 2` (4+2 = 6)? (ambiguity → `output_format` override). *Anchor:* `detection/postprocess.py::decode_yolo`.

**A4 · (L2) Why filter by confidence before NMS, and how does per-class NMS work?**
*Tests:* algorithm fundamentals and complexity.
*Strong answer:* 8400 raw candidates; the filter leaves a handful, making O(N²) greedy NMS trivial. Per-class via the **offset trick**: add `class_id × (max_coord+1)` to boxes so different classes never overlap, then one NMS. Suppress when IoU **>** threshold (ties keep). Mention `stable_sort` in C++ for deterministic ties.
*Follow-ups:* Soft-NMS? when does NMS hurt (crowds — people on a crossing)? *Anchor:* `postprocess.py::batched_nms`, `cpp/include/edgevlm/postprocess.hpp`.

**A5 · (L3) Small objects are missed in a 4K frame. Options and trade-offs?**
*Tests:* engineering judgement, cost awareness.
*Strong answer:* letterboxing 4K→640 destroys small objects. Options: higher input size (cost ∝ pixels), **tiling with overlap + merge NMS** (N× inference, keeps resolution), ROI crops from a cheap first pass, a detector with a stride-4 head, or a different model. In this project tiling is a **reflection step only** (after a normal pass finds nothing and the image is > 1.25 × tile), never the default, because it multiplies latency.
*Follow-ups:* how do you pick tile overlap? duplicates on seams? *Anchor:* `detection/tiling.py`, `RulePlanner.legal_actions`.

---

## § B — VLM inference

**B1 · (L2) Explain prefill vs decode, and why decode is memory-bound.**
*Tests:* core LLM-inference mental model.
*Strong answer:* prefill processes all prompt tokens in parallel (compute-bound, ≈ 90–115 ms for ~100 tokens here); decode produces one token per step and must read all weights for a single token's worth of math (memory-bandwidth-bound). Evidence: q4 decoder cut decode from **41.4 → 11.7 ms/token** because fewer bytes are read; prefill barely changed.
*Follow-ups:* what would batching do? speculative decoding? *Anchor:* `docs/interview/05`, `docs/BENCHMARKS.md`.

**B2 · (L2) What is the KV cache, and how big is it for your model?**
*Tests:* can compute, not just recite.
*Strong answer:* cache K and V per layer so each new token only computes its own Q/K/V; attention cost per step becomes O(context) instead of recomputing everything. Size: 30 layers × 2 (K,V) × 3 KV heads × 64 dim × 4 bytes ≈ **46 KB/token**; ~100-token prompt ≈ 4.6 MB. GQA (3 KV heads vs 9 query heads) makes it 3× smaller. Explain the empty `[1,3,0,64]` cache at prefill and `present.* → past_key_values.*` hand-back.
*Follow-ups:* fp16 cache? cache eviction for long contexts? *Anchor:* `smolvlm_onnx.py::_generate`.

**B3 · (L2) How do image features reach the language model?**
*Tests:* multimodal architecture understanding.
*Strong answer:* the processor inserts 64 `<image>` placeholder tokens (id 49190); the vision encoder returns 64 vectors; we **replace** the embeddings at those positions with the image features, then run the decoder on `inputs_embeds` (not ids). The count must match (guard raises `VlmError`) — a mismatch usually means image splitting differs from the export. `image_splitting=false` keeps it at 64 tokens; splitting multiplies tokens (global + tiles).
*Follow-ups:* why not cross-attention? (this family uses early fusion). *Anchor:* `_merge_image_features`, `test_image_features_replace_image_token_embeddings_in_prefill`.

**B4 · (L2) Generation never stops until the token limit. Why?**
*Tests:* debugging by reading configs.
*Strong answer:* wrong stop ids. `text_config.eos_token_id` is **2**, but chat turns end with `<end_of_utterance>` = **49279** (in `generation_config.json`). Collect stop ids from text_config, config, generation_config **and** the tokenizer. Test: `test_generation_loop_stops_at_eos_and_excludes_it`.
*Follow-ups:* how do you prevent runaway cost generally? (per-question `max_new_tokens` 3–40). *Anchor:* `build_model_info`.

**B5 · (L3) You asked the 256M model for JSON and it failed. What did you do?**
*Tests:* measurement-driven redesign; honesty.
*Strong answer:* measured first: it echoed my schema text, repeated keys and ran to 96 tokens (~5.8 s). Redesigned to **one short natural question per fact** with tiny token caps, a label-free caption, validity checks (`≥ 3 words`) + one explicit retry, and **no hard dependence on yes/no verification** (it said “Yes” to *blue circle = person*). Mention grammar-constrained decoding as the alternative that fixes format but not correctness.
*Follow-ups:* how would you measure answer accuracy? (small labelled set from public data; accuracy per question type). *Anchor:* `docs/interview/06` Findings 1–2.

---

## § C — Agentic inference

**C1 · (L1) What makes this “agentic” rather than a fixed pipeline? Show me a trace.**
*Tests:* clear definition, not buzzwords.
*Strong answer:* next step depends on *observations* (nothing found → lower confidence → tile → VLM fallback; junk caption → retry; budget gone → finish), tools are a fixed registry, state is explicit, every step is logged with a thought. Be honest: the default planner is a deterministic state machine by design (no extra model call on a tiny device); the LLM planner is optional and constrained.
*Follow-ups:* where would a learned planner help? *Anchor:* `agent/planner.py`, example trace in README step 6.

**C2 · (L2) How do you stop an agent from looping or burning compute?**
*Tests:* guard-rail thinking.
*Strong answer:* `max_steps`, optional wall-clock budget, `max_vlm_calls` (counted per object), repeat detector (same action > 2×), unknown tools/bad args become failed observations, and `finish` always runs so a report always exists. Each has a test (`test_guard_rails_unknown_tool_and_planner_loop`, `test_vlm_budget_is_enforced`).
*Follow-ups:* what about a slow tool? (time budget checked between steps; tool-level timeouts are a gap). *Anchor:* `agent/agent.py`.

**C3 · (L2) How do you make an LLM planner safe with a small, flaky model?**
*Tests:* constrained-action design.
*Strong answer:* the program generates the **legal actions**; the model only returns an **index**; invalid → option 0; single option → no model call. The LLM cannot invent a tool or arguments. Prompt injection via image text can at worst pick a legal but suboptimal action (it can still influence *answers* — a data-trust issue).
*Follow-ups:* how would you evaluate planner quality? (compare chosen vs rule action on logged states). *Anchor:* `LlmPlanner`, `test_llm_planner_*`.

**C4 · (L2) Which detections get a VLM call, and how do you avoid repeating work?**
*Tests:* cost control at the system level.
*Strong answer:* policy = `score × √(area/image)`, min area, top-k; then memory: crop signature = dHash (structure) + mean colour (dHash alone is colour-blind — there's a test), Hamming ≤ 6, refresh after N frames, invalid answers never cached; tracker ids for continuity. Trade-off: loose threshold = more hits but stale descriptions. Synthetic 5-frame test shows 80 % saved — say it's a best case and that the real-video number is still to measure.
*Follow-ups:* when would you invalidate the cache? lighting change? *Anchor:* `agent/memory.py`, `policy.py`, `tracker.py`.

**C5 · (L3) How would you evaluate the agent?**
*Tests:* evaluation design beyond accuracy.
*Strong answer:* layers: (1) unit tests with doubles for decisions; (2) golden traces for scenarios (found / reflect / fallback / budget); (3) task success on a labelled set (did we find and describe the right objects?); (4) cost metrics (VLM calls per object, ms per request); (5) failure taxonomy from logged traces. Regression-gate on 3–5 together, not accuracy alone.
*Follow-ups:* LLM-as-judge risk with a small VLM? *Anchor:* `tests/test_agent.py`, `RunReport.metrics`.

---

## § D — Edge / optimised inference

**D1 · (L2) You have fp32, fp16, int8, q4, q4f16 and bnb4 files. How do you choose?**
*Tests:* measurement discipline.
*Strong answer:* per component, not globally: load each variant on the target provider, run the same workload, compare load, vision, prefill, decode, end-to-end and answers. Result: **fp32 vision + int8 embed + q4 decoder** — load 11.7 → 2.1 s, decode 41.4 → 11.7 ms/token, same colours; all-q4 made the vision encoder ~2× slower; bnb4 decode 74.7 ms/token.
*Follow-ups:* what accuracy check beyond colours? *Anchor:* `docs/BENCHMARKS.md`, page 6 of `blockgram.drawio`.

**D2 · (L2) The int8 vision encoder will not load. Why, and what are your options?**
*Tests:* understanding of operator coverage.
*Strong answer:* `ConvInteger` is not implemented in the CPU provider build → a *runtime support* issue, not an accuracy one. Options: use fp32/q4 vision on CPU; re-export with QDQ quantisation (QLinearConv is supported); use a provider that implements it; or keep vision in fp16 on a GPU/NPU. fp16/q4f16 vision also failed at init on CPU for the same class of reason.
*Follow-ups:* how do you find unsupported ops before deployment? (load the model on the target EP in CI; `doctor --probe`). *Anchor:* Finding 3.

**D3 · (L3) Why was `bnb4` slower than fp32 while `q4` was 3.5× faster?**
*Tests:* depth on quantisation kernels.
*Strong answer:* weight-only 4-bit saves bandwidth only if the kernel dequantises efficiently; `q4` maps to `MatMulNBits` (optimised CPU kernel), `bnb4` uses a less optimised path with dequantisation overhead. Bit-width ≠ speed; always benchmark on the target kernels.
*Follow-ups:* what about activation quantisation? calibration? *Anchor:* Finding 4.

**D4 · (L2) You must run this on a Jetson-class board next week. What changes and what do you measure?**
*Tests:* deployment planning.
*Strong answer:* provider list (TensorRT → CUDA → CPU) with `onnxruntime-gpu` for the JetPack; fp16 vision encoder becomes viable; engine caching and static shapes; threads and power mode; thermal soak. Measure the same table (load, vision, prefill, decode, detector pre/infer/post, RSS, power). Keep the config-driven approach (`tiny_device.yaml` as a starting point).
*Follow-ups:* what if TensorRT rejects an op? (partition → CPU fallback, check the split). *Anchor:* `docs/interview/07`.

**D5 · (L3) After tuning, where is the next bottleneck and what would you do?**
*Tests:* profiling mindset.
*Strong answer:* the vision encoder (~1.1 s per crop ≈ 67 % of per-object time). Levers: fewer crops (top-k, memory, tracker), smaller input resolution, feature cache (done), accelerator provider, a lighter vision backbone. “Other” time (~19 %) is derived — I'd add a stage timer before claiming more.
*Follow-ups:* batching crops through the encoder? *Anchor:* page 6 of `blockgram.drawio`.

---

## § E — C++ runtime inference

**E1 · (L1) Why C++ for the detector and not for the whole system?**
*Tests:* architecture reasoning.
*Strong answer:* split compute: the detector runs every frame (lean, portable, no Python/GIL/interpreter), the VLM + agent run rarely and need a tokenizer and the idefics3 image processor that are costly to port correctly. `IDetector` makes the runtime swappable (ONNX Runtime today; a vendor SDK runner on an automotive SoC later).
*Follow-ups:* what would a full C++ VLM need? (tokenizer, image splitter/resizer, sampling). *Anchor:* `docs/interview/08`.

**E2 · (L2) Walk me through the design of `OrtYoloDetector`.**
*Tests:* C++ design quality.
*Strong answer:* RAII (session built in the constructor), `IDetector` virtual interface with `final` implementation, reused `blob_` buffer so no per-frame allocation, `Ort::Value::CreateTensor` wraps existing memory (no copy), input name/shape read from the model (dynamic dims fall back to config), timings measured per stage, JSON CLI.
*Follow-ups:* thread-safety? (`Run` is thread-safe but `blob_` is shared state → one detector per thread). *Anchor:* `cpp/src/ort_yolo_detector.cpp`.

**E3 · (L2) How do you keep Python and C++ implementations consistent?**
*Tests:* testing strategy for ports.
*Strong answer:* same algorithm, same rounding (`std::nearbyint` ≈ Python `round`), mirrored tests with identical numbers (letterbox 1280×720, both tensor layouts, YOLOv5 objectness, NMS). The C++ test **caught a real bug** (channels-last tensor transposed) that the Python side did not have. Next step: golden-file tests (Python writes input → expected detections, C++ reads).
*Follow-ups:* floating-point differences? tolerance policy. *Anchor:* `cpp/tests/test_postprocess.cpp`.

**E4 · (L2) The Python↔C++ boundary is a subprocess with JSON. Defend or replace it.**
*Tests:* pragmatism and trade-offs.
*Strong answer:* simple, robust, language-agnostic, easy to debug; cost = process start + PNG encode per call, acceptable when the detector runs a few times per request. For frame-rate video: long-running server mode (stdin/stdout or socket), shared memory, or a pybind11/shared-library binding. I made the boundary an Adapter so it can change without touching the agent.
*Follow-ups:* how do you handle crashes/timeouts? (return code + stderr → `DetectorError`, 60 s timeout). *Anchor:* `detection/cpp_cli.py`.

**E5 · (L3) What typically goes wrong when you first run ONNX Runtime C++ on a new device?**
*Tests:* real-world deployment experience.
*Strong answer:* ORT/OpenCV ABI/version mismatch or missing DLL/`.so` on the path; model IR/opset newer than the runtime; wide-char paths on Windows; execution-provider library missing → silent CPU fallback; dynamic shapes where static are expected; wrong output layout assumption; threads oversubscription. Mitigations: version-pin, `doctor`-style probe, log providers actually used, golden test.
*Follow-ups:* how do you cross-compile for ARM? *Anchor:* `cpp/README.md`.

---

## § F — System / production inference

**F1 · (L2) How do you define and measure a latency budget?**
*Tests:* performance engineering basics.
*Strong answer:* decompose into stages (processor, vision, prefill, decode, detector pre/infer/post), report p50/p95 not just means, separate warm and cold, record environment + config with every run (`benchmark` writes JSON). Budget per object ≈ 1.2–1.5 s here; multiply by objects (capped by `top_k`) and add the detector.
*Follow-ups:* how do you detect regressions? (benchmark JSON in CI on a reference device). *Anchor:* `runtime/profiler.py`, `cli.py::cmd_benchmark`.

**F2 · (L2) Model load time and memory matter on a tiny device. What did you do?**
*Tests:* resource management.
*Strong answer:* mixed precision cut load 11.7 → 2.1 s and weights from ≈ 0.98 GB to ≈ 0.47 GB; lazy `transformers` import; one process-wide session per model; single-entry feature cache; reused buffers in C++. Gap: peak RSS is not measured yet — I'd add `psutil` sampling to `benchmark`.
*Follow-ups:* memory-mapped weights? keeping the VLM unloaded until first needed? *Anchor:* `docs/BENCHMARKS.md`.

**F3 · (L2) What would you log/trace in production?**
*Tests:* observability.
*Strong answer:* the `RunReport` JSON (task, detections, descriptions, **agent trace**, metrics), per-stage timings, counters (VLM calls, cache hits, vision-cache hits), config + versions, model file variants, and failure reasons as observations. Add sampling of inputs/outputs for later evaluation (with privacy review).
*Follow-ups:* PII in images? on-device retention policy? *Anchor:* `pipeline/report.py`.

**F4 · (L2) How does the system fail gracefully?**
*Tests:* resilience.
*Strong answer:* missing model → `ModelFileError` with the path and a `doctor` hint; unavailable execution provider → logged drop and CPU fallback; nothing found → reflection ladder → graceful summary; junk VLM output → retry then `valid=False` (never cached); budget exhausted → observation, not crash; `finish` always executed.
*Follow-ups:* what is *not* handled? (tool timeouts, OOM, corrupt frames). *Anchor:* `ort_session.py`, `tools.py`, `agent.py`.

**F5 · (L3) Scale this to a 10-camera video system.**
*Tests:* system design.
*Strong answer:* per-camera tracker + memory; frame skipping (`--every N`); detector in a long-running service (C++); a **bounded async VLM queue** with priorities and drop policy (VLM is the bottleneck: ~1.2–1.5 s/object); cache TTL/refresh to catch changes; back-pressure and per-camera budgets; metrics per stream; one VLM instance shared across cameras. State what's not built (async queue, server mode).
*Follow-ups:* fairness between cameras? what if the scene changes fast? *Anchor:* `pipeline/video.py`, `docs/interview/04`.

---

## § G — Forward-deployed engineer track

**G1 · (L2) A customer says “it doesn't detect my product” on their site. Your first 30 minutes?**
*Tests:* triage, customer empathy, systematic debugging.
*Strong answer:* reproduce with their image (`describe` / `run`), read the **agent trace** to see which step failed (vocabulary? threshold? crop?), run `doctor --probe` to rule out setup, lower the threshold / tiled pass, collect 20–50 samples, check labels vs their product name (closed vocabulary), propose options: synonyms, fine-tune, open-vocabulary detector, or VLM-only fallback. Communicate what you know / don't know and a timeline.
*Follow-ups:* what if it works in the lab but not on site? (lighting, resolution, thermal throttling). *Anchor:* `LabelResolver`, README troubleshooting.

**G2 · (L2) New hardware you've never used, due in a week. Plan?**
*Tests:* deployment planning under uncertainty.
*Strong answer:* day 1 baseline (CPU, same config); day 2 provider/precision probes (which files load? — Finding 3); day 3 measure the standard table; day 4 optimise the dominant stage; day 5 soak/thermal + failure drills; day 6 docs + handover (config file, known limits). Keep the benchmark JSON as the contract with the customer.
*Follow-ups:* what if the vendor SDK is the only way? (`IDetector` subclass). *Anchor:* `docs/BENCHMARKS.md` template.

**G3 · (L1) Explain the system to a non-technical stakeholder in two minutes.**
*Tests:* communication.
*Strong answer:* “You ask in plain words; a fast detector finds candidates; a small AI model describes only the few that matter; the system shows its steps so you can audit it; everything runs on the device, nothing leaves it.” Then cost: “a described object costs about a second or two of compute; we cap how many.”
*Follow-ups:* what are its limits? (256M model errors on condition, verification unreliable — say so). *Anchor:* README intro.

**G4 · (L3) The customer wants 5 ms latency and 99 % accuracy on a tiny board. Respond.**
*Tests:* negotiation, honesty.
*Strong answer:* decompose: detector-only path can plausibly meet latency (measure!), VLM descriptions cannot (≈ 1.2–1.5 s per object here). Propose tiers: detector in real time, VLM asynchronously on a budget, offline re-processing; define accuracy per *question type* and an evaluation set with them; agree acceptance tests before building.
*Follow-ups:* what would you say if they insist? (show measured table; options and costs). *Anchor:* page 5 of `blockgram.drawio`.

**G5 · (L2) Why run models locally, and what leaves the device?**
*Tests:* privacy/compliance thinking.
*Strong answer:* offline processor (`HF_HUB_OFFLINE`, `local_files_only`), no telemetry; outputs are JSON/images saved locally; the trace gives auditability; cloud fallback would be an explicit, configurable backend (not present). Mention data retention and PII handling as customer decisions.
*Follow-ups:* model provenance/licensing? *Anchor:* `smolvlm_onnx.py::_load_processor`.

---

## § H — Staff-level track

**H1 · (L3) Design the technical strategy for a perception platform that must survive model changes.**
*Tests:* architecture and long-term thinking.
*Strong answer:* stable interfaces (`Detector`, `VLM`, `Tool`, `Planner`), registry + config-driven composition, a measurement harness (benchmark JSON + eval sets) as the contract, parity tests across runtimes, ADR/decision log, deprecation path. Show that adding a backend touched **one class + one register line + YAML**.
*Follow-ups:* how do you stop interface bloat? versioning? *Anchor:* `docs/interview/02`, page 8 of `blockgram.drawio`.

**H2 · (L3) Build vs adopt: open-vocabulary detector, vendor runtime, bigger VLM?**
*Tests:* decision framework.
*Strong answer:* criteria: accuracy gain on *our* eval set, latency/memory on target, licence, integration cost behind existing interfaces, risk. Prototype behind `Detector`/`VLM` first (cheap), measure with the same harness, decide with data. Record the decision (ADR).
*Follow-ups:* when is building right? (differentiating, tight device constraints). *Anchor:* `docs/interview/06` decision log D1–D7.

**H3 · (L3) How do you define quality for a VLM feature and prevent regressions?**
*Tests:* evaluation leadership.
*Strong answer:* metrics per question type (colour, text, condition), calibration of “invalid” rates, call/latency cost, trace-level failure taxonomy; a frozen public eval set + a rolling sample from the field; gate changes on cost-and-quality together; track variance (greedy decoding for reproducibility). Be candid that today the project has only spot checks.
*Follow-ups:* what if the metric disagrees with user perception? *Anchor:* `docs/interview/06` caveats.

**H4 · (L3) Tell me about influencing a team to measure before optimising.**
*Tests:* leadership without authority.
*Strong answer:* use a concrete story: the precision study (everyone assumed “smaller is faster”; data showed all-q4 slowed the vision encoder 2× and bnb4 was slower than fp32) → shared table, reproducible command, decision log. Show how you made measurement cheap (`benchmark` writes JSON) so adopting it cost nothing. Add a real example from your own work experience here.
*Follow-ups:* what if a senior disagrees with the data? *Anchor:* `docs/BENCHMARKS.md`.

**H5 · (L3) Tell me about a decision you reversed and what it taught you.**
*Tests:* intellectual honesty, learning loop.
*Strong answer:* pick one: JSON prompts → short questions; crop padding 0.15 → 0 (padding pulled neighbours into the crop and captions described the scene); VLM verification hard filter → off/soft flag. State the evidence, the cost of being wrong, and the process change (“run the real model on real crops before choosing a prompt”).
*Follow-ups:* what's still likely wrong in the project? (list the gaps: no real detector run, no eval set, C++ binary not built). *Anchor:* `docs/interview/06` Findings 1, 2, 7.

---

## Bonus — 6 “curveball” prompts (one line each, answer in 60 s)
1. “Your fastest config is also your least accurate. What do you ship?” (define the acceptance metric first; offer tiers)
2. “Why not use a bigger VLM?” (memory, load time, latency budget; show the measured table; upgrade path behind `VLM`)
3. “What would you remove from this project?” (regex parser if an LLM parser proves better; the LLM planner if unused)
4. “How does this relate to your automotive work?” (same discipline: budgets, determinism, measurement, safety-minded fallback; no confidential specifics)
5. “What's the biggest risk in the project?” (unmeasured detector quality and no accuracy eval — and your plan to close it)
6. “Show me one thing you are proud of.” (the findings log + parity test that caught a real bug)
