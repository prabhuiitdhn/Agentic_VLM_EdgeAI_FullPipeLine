# 09 — Interview Q&A bank (answers grounded in this project)

Format: **Q** → short answer you can say in ~30 s → *(follow-up depth / file)*.

## System design
**Q. Walk me through the system.** Prompt → goal parser → agent loop → detector (ONNX/C++) → select top-k → short VLM questions per crop → report with trace. Hot path (detector) vs cold path (VLM). *(01)*

**Q. Why not just send the whole image to the VLM?** Cost and precision. Whole-image VLM = ~1 s vision encoder + long prompt for every request and weak localisation. Detector first gives boxes cheaply; the VLM only sees the few crops that matter, and I can budget it. *(04)*

**Q. Why an agent loop and not a fixed pipeline?** Because inputs fail in different ways: nothing detected, noun not in vocabulary, useless VLM answer, budget exhausted. A loop that observes and recovers handles these without `if` pyramids. The default planner is still deterministic. *(04)*

**Q. How do you keep the agent from going off the rails?** Step cap, time budget, VLM-call budget, repeat guard, tools are a fixed registry, the LLM planner only picks from legal actions the program generated, unknown tools become failed observations. *(04)*

**Q. How would you scale to video / many cameras?** Tracker + crop-signature memory so a described object is not re-described; per-frame budget; async VLM queue (not built); long-running detector server instead of process-per-call. *(04, 08)*

## VLM / ONNX
**Q. Explain the KV cache.** Store each layer's K,V for past tokens so each new token only computes its own Q,K,V → decode is O(context) per step instead of recomputing everything. Here ≈46 KB/token (30 layers×2×3 KV heads×64×4 B). *(05)*

**Q. Prefill vs decode?** Prefill processes the whole prompt in parallel (compute-bound); decode produces one token per step (memory-bandwidth-bound). Quantising weights helps decode most — measured 41→11.7 ms/token. *(05, 06)*

**Q. Why is the vision encoder dominant?** ~1.1 s per crop fp32, runs once per image regardless of answer length. So: cache features across questions, send few crops, shrink input, or move it to an accelerator. *(06)*

**Q. What did you do when the VLM output wasn't what you wanted?** Measured it: JSON prompts failed, caption with label hint was biased, yes/no verification ≈ chance. Redesigned to short questions, label-free caption, validity check + retry, verification off by default. *(06)*

**Q. How do you validate VLM outputs?** Length/validity checks, retries, per-aspect short answers, never cache invalid answers, optional soft verification flag; and an evaluation set is the next step (accuracy per question type on public data). *(06)*

**Q. Why not constrained/grammar decoding?** It would fix *format* but not *correctness*; short questions solved format at near-zero cost. Worth adding if a downstream consumer needs strict schemas.

**Q. Why `eos` handling matters?** `text_config.eos_token_id` = 2 but the chat turn ends with `<end_of_utterance>` = 49279; only stopping on 2 → always runs to the token limit. *(05)*

## Detector / C++
**Q. Explain letterbox and its inverse.** Aspect-preserving resize + pad to square; map back with `(x − pad)/scale` and clip. Common bug: forgetting pad on non-square images. *(03)*

**Q. NMS — complexity and per-class?** Greedy O(N²) worst case; filter by confidence first; per-class via offset trick. *(03)*

**Q. YOLOv5 vs v8 output differences?** v5 has an objectness column (score = obj × cls); v8/v11 don't, and are usually channels-first `(4+nc, N)`. Auto-detected using the label count. *(03)*

**Q. Why C++ for the detector only?** Hot path; pure math + ONNX Runtime; the VLM's tokenizer/processor would be costly to port. `IDetector` makes the runtime swappable. *(08)*

**Q. How do you keep Python and C++ consistent?** Same algorithms, same rounding, mirrored tests (and a caught porting bug); next: golden-file tests. *(08)*

## Quantization / edge
**Q. Dynamic vs static quantization?** Dynamic: weights int8 offline, activations at runtime, no data. Static: calibrates activation ranges with representative data (QDQ). Conv nets generally need static; transformer linears do fine with dynamic/weight-only. *(07)*

**Q. 4-bit was slower for you — why?** `bnb4` dequantises with a less optimised CPU path (74.7 ms/token vs 41.4 fp32), whereas `q4` (MatMulNBits) was 11.7. Weight-only 4-bit only wins if the kernel is good. Measure per provider. *(06)*

**Q. int8 vision encoder failed — why?** `ConvInteger` is not implemented in the CPU provider build → operator coverage, not accuracy. On other providers (or after re-export with QDQ) it could work. *(06)*

**Q. What would you change for a Jetson / NPU?** Provider list (TensorRT/CUDA), fp16 vision encoder, engine caching, static shapes, calibrated int8 for the detector, power/thermal benchmarking. *(07)*

## Engineering practice
**Q. How is it tested?** 70+ pytest tests: pure logic, ONNX Runtime with a synthetic graph, the decode loop with fake sessions (KV growth, mask extension, image-slot replacement, stop handling), agent scenarios with doubles, and real-weights integration tests that auto-skip. C++ logic tests compile standalone. *(02)*

**Q. What are the weaknesses?** Detector real-image quality unmeasured (no weights yet); VLM accuracy only spot-checked on synthetic crops; regex goal parser; C++ binary not yet built here; single-image batch; no async. Say them first. *(00)*

**Q. What would you do with another month?** (1) public labelled eval set → accuracy per question type; (2) real-video cache-savings number; (3) build + benchmark the C++ binary and a Jetson/Pi run; (4) open-vocab detector behind the same interface; (5) async VLM queue + server mode; (6) vision-encoder optimisation (resolution, fp16/int8 on an accelerator).

## Behavioural (STAR, from this project)
* **Situation:** VLM answers were unreliable. **Task:** make the agent useful with a 256M model. **Action:** measured prompt styles, found JSON/verification failing, redesigned to short questions + validity checks + soft verification. **Result:** colours and positions correct on all tests; failures flagged instead of trusted.
* **Situation:** quantised model files existed but some didn't run. **Task:** pick a precision. **Action:** loaded every variant, benchmarked combos. **Result:** mixed precision, 3.5× faster decode, 5.5× faster load, identical answers.
