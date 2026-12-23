# Interview questionnaire — multi-agent MoE, on-device VLM, Amba deployment (coach format)

How to use: read the question, **try to answer out loud for 2 minutes**, then open the hint, then the model answer. Every answer points to
evidence in this repository (`multi_agent_moe/`, `amba/`). Numbers are **MEASURED** (laptop CPU), **DERIVED** or **ASSUMED** and labelled so.

---

## A. Multi-agent mixture of experts (concepts)

**A1. Is this a real mixture of experts?**
*Hint:* who learns the router? where does the mixing happen?
*Answer:* No. It is a **system-level** mixture with a hand-built, input-aware gate (competence ÷ (1 + λ·cost)); no learned router weights or load-balancing loss;
the experts are separate models. Same idea as Mixtral (conditional computation), different mechanism. Evidence: `agents/router.py`.

**A2. When does combining experts help?**
*Hint:* Condorcet; what assumption breaks?
*Answer:* When errors are **uncorrelated** and confidence is **calibrated**. Measure error overlap and the oracle (any expert right = 1.00 here) before building the combiner; the best single expert was already 0.95, so the headroom was small. Two VLM experts that share weights are the weakest kind of diversity.

**A3. Did debate beat plain voting, and what did real data show?**
*Hint:* which baselines isolate what talking adds, and was the test data chosen by you?
*Answer:* No. On the earlier hand-made stress set (N = 42) debate only tied voting (0.93 vs 0.93). On **real COCO images** (N = 59, boxes from the detector, colour from human captions) the best single VLM scored **0.93**, the all-3 vote 0.97 (not significant, p = 0.5), top-2 vote-only 0.75 and top-2 **with debate 0.63** (p < 0.001 vs the best VLM; vs vote-only 8 items lost, 1 gained, p = 0.04). Cause: the pixel agent is 0.42 on real scenes (the box contains sky and road) but the gate trusts it with a prior of 0.85 that fit synthetic and clean items, and its confidence carries no information (0.72 right vs 0.67 wrong). Lesson: evaluate on data you did not choose; fix the gate (learn trust from labels per scene type, crop to the object) on a separate split.

**A4. Derive the belief revision.**
*Hint:* geometric pool, exponents, stubbornness σ.
*Answer:* `b'ᵢ(v) ∝ Πⱼ bⱼ(v)^eᵢⱼ`, `eᵢᵢ = σ + (1−σ)wᵢ`, `eᵢⱼ = (1−σ)wⱼ`. Product = Bayes with independent evidence; a confident "no" vetoes; a 0.02 floor prevents absolute vetoes. The independence assumption fails when agents share a failure mode.

**A5. What is the failure mode of confidence-driven concession, and how do you detect and fix it?**
*Hint:* an over-confident wrong peer.
*Answer:* The correct agent concedes to a confident wrong one (figure 5B in the PDF). Detect with reliability diagrams / ECE, an audit of "conceded to a wrong peer", and an injected always-confident-wrong scripted agent. Fix with per-agent temperature scaling, a cap on peer influence, requiring new evidence, and learning trust from ground truth, **not** from agreement (agreement is circular).

**A6. You found a bug by distrusting a result. Tell the story.**
*Hint:* a cache keyed on `id(image)`.
*Answer:* Debate scored 0.79 vs 0.91 vote-only. Replaying one item alone disagreed with the batch run, which pointed to state leaking between items: the pixel agent cached image quality by `id()` of the array, and ids are recycled after the array is freed, so a new frame inherited the previous frame's score. Fixed by holding the reference and comparing identity (0.79 → 0.88). Lesson: a surprising result is a bug until proven otherwise.

## B. Real time and edge

**B1. What dominates latency and what do you cut first?**
*Hint:* per crop.
*Answer:* The vision encoder (0.6–1.1 s per crop, ≈ 90 %). Levers in order: fewer crops, temporal cache, deadline with graceful degradation, fewer threads. Averages hide deadline misses: report p95.

**B2. Why 8 threads is not 8× faster?**
*Answer:* 2.9× faster for 2.7× the CPU (≈ 36 % parallel efficiency): Amdahl plus memory bandwidth. On a shared device use fewer threads.

**B3. Why does the pipeline load identical weights once?**
*Answer:* Two VLM agents differ only in prompt and crop; loading the weights twice cost RAM only: RSS 1981 → 1201 MB (−39 %), identical answers and latency.

**B4. Design the on-device app (35 minutes).**
*Hint:* three tiers.
*Answer:* LIVE (detector + tracker + cache, 20–40 ms), TAP (one VLM agent + geometry, ≈ 1–1.5 s derived), DEEP (full mixture + debate, ≈ 3.4–4.4 s per object, ≈ 4 cores measured). Memory is the scarce resource; phone numbers are **assumed** (2–4× slower) until measured. See `multi_agent_moe/docs/02_SYSTEM_DESIGN_INTERVIEW.md`.

## C. Amba deployment

**C1. Why three flexibins instead of one?**
*Hint:* what runs once and what runs per token?
*Answer:* The vision encoder runs once per crop; embed and decoder run per token; a static graph cannot contain a dynamic generation loop, so the loop lives on the host.

**C2. Why is prefill slow on this design?**
*Hint:* count the decoder runs.
*Answer:* The decoder is a static one-token graph: an 86-token prompt costs ~86 runs instead of one batched pass, and each run moves ~11.8 MB of KV in and out of DRAM (DERIVED): ≈ 1 GB read + 1 GB written per prompt.

**C3. Streaming and partial buffers: do they remove that cost?**
*Hint:* activations vs persistent state.
*Answer:* No. Streaming keeps intermediate activations on-chip between layers; the KV cache persists across runs and is far too large to stay on-chip, so it is DRAM traffic every step. Levers: fp16 KV, fewer image tokens, smaller window, aliasing output to input buffers (VERIFY).

**C4. How did you validate the Python port?**
*Hint:* where did logits first diverge?
*Answer:* Prompt ids and pixels match the Hugging Face processor exactly. Then I compared the batched dynamic pass, a one-token dynamic loop (equal to 4e-5) and the static window: the window diverged from step 1. The graph writes the new key at `sum(mask) − 1`: a **right-padded** cache, not the left-padded slide of the C++ reference. With `kv_layout: right_padded` the emulated pipeline answers `'red.'` like the reference. Still to verify on the board.

**C5. Why convert the FP32 ONNX and not the int8 file?**
*Answer:* The int8 / q4 / bnb4 files use ONNX Runtime-specific operators the ADK parser cannot read; the ADK quantises itself with DRA.

**C6. int64 inputs: what do you do?**
*Answer:* The ADK data format has no 64-bit integer. Expose int32 (and uint8 for bool) inputs and insert `Cast` nodes back to int64 inside the graph; set the host dtypes to int32.

**C7. What can the PC emulator prove, and what not?**
*Answer:* It proves the host logic (prompt, preprocessing, masks, positions, KV window, decoding). It cannot prove the compiled flexibin: quantisation error, operator support, NPU accuracy.

**C8. Which parts of your conversion script are unverified?**
*Answer (be explicit):* The script was never run. VERIFY items: vision-encoder `NonZero`, int64 casts, 63/61 IO tensors, dotted tensor names, KV layout, the SDK Python binding names (all config).

## D. Severity-aware decisions

**D1. How does latency interact with severity?**
*Hint:* what must never wait for a language model?
*Answer:* CRITICAL acts on the detector at once and the VLM only confirms; HIGH gets a short, token-capped answer in a tight budget; MEDIUM / LOW get longer answers or are deferred. The planner picks the largest token budget that fits a latency model (placeholders until measured, then an EMA learned from real runs) and falls back to the detector with a stated reason.

**D2. What is the first measurement on the board?**
*Answer:* Per-stage times (vision, prefill, decode), peak memory, then replace the latency placeholders in `severity.latency` and re-run `python -m amba_vlm plan`.

## E. Rapid-fire (one line each)

| Question | Answer |
|---|---|
| Why geometric pooling? | independent evidence, confident veto |
| Why independent opening claims? | prevents herding |
| What terminates the debate? | round cap, one juror, contested flag |
| Why report p95? | deadline misses hide in the tail |
| Licence trap? | Ultralytics YOLOv5/8/11 are AGPL-3.0; YOLOX is Apache-2.0 |
| Biggest honest limit? | N = 42, optimistic detector recall, 2-CPU emulation ≠ ARM/NPU |
