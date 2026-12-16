# 06 — Experiments & findings (the most valuable note for interviews)

“I measured it, found X, so I changed Y.” Everything below was run on **your real SmolVLM-256M files**, CPU only
(Intel i7-11850H, 8C/16T, 32 GB, ONNX Runtime 1.23.2, Windows). Reproduce with the commands in the README.

## Finding 1 — the 256M VLM cannot follow a JSON-schema prompt
**Setup:** first design asked for one JSON object (`matches`, `summary`, `color`, `condition`) with descriptions of each field.
**Observed:** it echoed my template (`"matches": true if it really is a cup, otherwise false`), repeated keys (`"condition"` four times), invented values, and ran to the full 96-token limit (≈5.8 s).
**Decision:** drop JSON mode. Ask **one short natural question per fact** (`What is the main color of this cup? Answer in one or two words.`), cap tokens per answer.
**Why it matters:** structured output reliability scales with model size/instruction tuning; for tiny models, constrain the *interface*, not the model.

## Finding 2 — what the model *can* do (synthetic crops: red square, blue circle, “STOP” sign)
| Question style | Result |
|---|---|
| Colour (`one or two words`) | ✅ Red / Blue / Red — correct on every case |
| OCR (`What text is written…`) | ✅ “STOP”; ✅ “None/Nothing” when no text |
| Plain caption `Describe this image in one sentence.` | ✅ “In this image there is a blue circle and a red square.” |
| Caption **with the detector label in the prompt** | ❌ “Person is blue.”, “1.”, “Stop.” — the label hint biased/confused the answer |
| Condition (`new, worn or damaged`) | ⚠️ unreliable: called a plain red square “Broken”; “Out of 100” once |
| Yes/No verification (`Is this a ball?`) | ❌ about chance — **said “Yes” to “is this blue circle a person?”**, “No” to a real STOP sign |
**Decisions:** caption prompt carries no label; captions < 3 words are rejected and retried with an explicit prompt (`valid_caption`);
**VLM verification is off by default and, when on, is only a flag** (“VLM disagrees with detector”), never a filter.
*Caveat:* synthetic shapes, small sample — enough to drive design decisions, **not** a benchmark. Next step is a labelled set from public data (e.g. COCO crops) to compute accuracy per question type.

## Finding 3 — which ONNX variants run on the CPU provider
| Part | `""` fp32 | `_fp16` | `_int8` | `_q4` | `_q4f16` | `_bnb4` |
|---|---|---|---|---|---|---|
| vision | ✅ | ❌ init error | ❌ `ConvInteger` not implemented | ✅ | ❌ init error | ✅ |
| embed | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| decoder | ✅ | ✅ (slow load) | ✅ | ✅ | ✅ | ✅ |
**Lesson:** “the file exists” ≠ “it runs on your target”. Operator coverage of the execution provider decides which quantisation is usable. That is why `doctor --probe` actually loads and runs the models.
Per-part variants (`vision_variant`, `embed_variant`, `decoder_variant`) exist because of this finding.

## Finding 4 — quantisation is not uniformly good (2 objects × 3 questions, agent run, warm)
| Config (vision / embed / decoder) | Load | Vision enc. | Prefill | Decode / token | Agent run | Answers |
|---|---|---|---|---|---|---|
| A fp32 / fp32 / fp32 | 11.7 s | 1077 ms | 111 ms | 41.4 ms | 4986 ms | same |
| **B fp32 / int8 / q4** | **2.1 s** | 1125 ms | 115 ms | **11.7 ms** | **4479 ms** | **same** |
| C fp32 / int8 / int8 | 2.0 s | 1274 ms | 87 ms | 19.4 ms | 5368 ms | same |
| D fp32 / int8 / bnb4 | 2.3 s | 1406 ms | 206 ms | 74.7 ms | 8018 ms | same |
| (all-q4 incl. vision; 2 threads; **cold**, so only indicative) | 1.5 s | **2287 ms** | 244 ms | 18.3 ms | 7665 ms | same colours |
**Takeaways**
* B wins: **5.5× faster load, 3.5× faster decode**, identical colours. It is the default.
* `bnb4` is *slower* than fp32 for decode on this CPU (dequantisation overhead) — 4-bit is not automatically faster.
* Quantising the **vision encoder** made it ~2× *slower* here and is not needed; the decoder is where the bytes-read-per-token saving matters.
* After B, the **vision encoder (~1.1 s per crop) dominates** — that is the next optimisation target (smaller input resolution, GPU/NPU provider, fewer crops, feature cache — already done).
* Quality check was colour-only; broader accuracy check still to do before claiming “no quality loss”.

## Finding 5 — cache and call-count effects (real model)
2 objects, 3 questions each → 6 VLM questions but **2 vision-encoder runs** (4 feature-cache hits). On video, the object memory turns repeated crops into 0 VLM calls (synthetic test: 5 identical frames → 80 % saved; real-video number still to measure).

## Finding 6 — the C++ port had a bug the tests caught
Channels-last YOLO tensors were being transposed in C++ (layout detection branch order). Fixed and covered by `cpp/tests/test_postprocess.cpp`. Same logic in Python was right; **port tests are not optional**.

## Finding 7 — real street photos: crop padding changed the captions (your `input_images`)
**Setup:** 6 crops from `image_1.jpg` / `image_2.jpg` (pedestrians, cars; boxes **hand-placed by me** because no detector weights exist), 3 caption prompts × padding 0.15 vs 0.
**Observed with padding 0.15 + generic prompt:** the caption described the *scene around* the object — “In the background I can see a statue, trees, people…”, “There are two cars in the foreground”.
**Observed with padding 0:** the same generic prompt gave clean, correct captions — “A man in white shirt walking on the street”, “A yellow car”, “A white car is parked on a road”, “Woman walking on the road”.
Label-specific prompts (“Describe the person…”) were correct but terser (“He is walking across the crosswalk”) and sometimes < 3 words (“Yellow car”, “Taxi”) which the validity check rejects.
**Decision:** `crop_padding` default 0 (generic caption prompt kept). Note this *reverses* the intuition “give the VLM context”: for a *describe-the-object* task, extra context is a distractor.
**Also seen on the real photos:** colours mostly right (white shirt, black outfit, yellow taxi, red car; silver car → “White”); one wrong (“Red” for a pedestrian whose box overlapped a neighbour in red — a box-quality issue, not a VLM one); positions are exact (geometric); ~1.5–2.3 s per object (vision encoder + 3 short questions).
**Open-vocabulary fallback on a real photo** (`Find the zebra crossing and tell me what color the stripes are`, no detector involved): VLM answered “White” (correct).
*Caveat:* 6 crops, my own boxes, my own eyes as ground truth — enough to choose a default, not an accuracy claim.

## Decision log (ADR style)
| # | Decision | Alternatives | Why |
|---|---|---|---|
| D1 | Questions over JSON | JSON schema, grammar-constrained decoding | measured failure; constrained decoding would fix format but costs engineering and doesn't fix wrong answers |
| D2 | Rule-based planner default | LLM planner | zero extra latency, deterministic; LLM planner kept as opt-in over legal actions |
| D3 | Python for VLM+agent, C++ for detector | all-C++, all-Python | detector = hot path; VLM needs tokenizer/processor (heavy in C++) |
| D4 | Closed-vocab detector + VLM fallback | open-vocab detector | tiny, fast, quantisable; fallback covers novel nouns; open-vocab is the upgrade |
| D5 | VLM verify = soft flag | hard filter | measured ≈ chance |
| D6 | Mixed precision B | all-fp32 / all-q4 | measured table above |
| D7 | Mock/fake models only in `tests/` | demo with fakes | product never pretends; tests stay fast and offline |

## Questions this note prepares you for
“Tell me about a time a model didn't behave as expected.” · “How do you choose quantisation?” · “Why is 4-bit slower?” · “How do you know your VLM output is right?” · “What would you do next?”
