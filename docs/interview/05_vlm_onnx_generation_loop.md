# 05 — SmolVLM-256M on ONNX Runtime: the generation loop

File: `edgevlm/vlm/smolvlm_onnx.py`. Test with fake sessions: `tests/test_smolvlm_loop.py`. Real-weights tests: `tests/test_real_vlm.py`.

## The model (facts from *your* `config.json`)
Architecture `idefics3`: SigLIP-style **vision encoder** (12 layers, hidden 768, 512×512 input, patch 16 → 1024 patches) → pixel-shuffle ×4 → **64 image tokens**
(`image_seq_len: 64`) → **text decoder** (30 layers, hidden 576, 9 attention heads, **3 KV heads = grouped-query attention**, head_dim 64, vocab 49280).

## Why three ONNX files?
| File | Input → output | Runs |
|---|---|---|
| `vision_encoder.onnx` | `pixel_values` (+ `pixel_attention_mask`) → `image_features` | **once per image** |
| `embed_tokens.onnx` | `input_ids` → token embeddings | every step (tiny) |
| `decoder_model_merged.onnx` | `inputs_embeds`, `attention_mask`, `position_ids`, `past_key_values.*` → `logits`, `present.*` | every step |

Separating them lets the image encoder run once, lets you quantise each part differently, and keeps the decoder a plain “embeddings in, logits out” graph.
“Merged” = one decoder graph that handles both **prefill** (no past) and **decode** (with past) via an `If` node.

## The loop (read the code next to this)
1. **Processor** (`transformers`, offline): chat template → text with 64 `<image>` placeholder tokens; image → `pixel_values`.
2. **Embed** all prompt tokens.
3. **Merge**: replace embeddings at `<image>` positions (`input_ids == image_token_id`, id 49190) by the vision features. Count must match: 64 slots ⇔ 64 feature vectors, else `VlmError` (guards a config mismatch such as image splitting).
4. **Prefill**: feed the whole prompt with an *empty* KV cache (`[1, 3, 0, 64]` per layer per K/V) → logits for the last position + K/V for every prompt token.
5. **Decode** (repeat): `argmax` of the last logits → next token id → embed *that one token* → decoder with the cache → append K/V. Stop at a stop id or `max_new_tokens`.
6. Decode token ids with the tokenizer.

## KV cache — be able to explain this on a whiteboard
Without a cache, producing token *t* recomputes attention for all *t* previous tokens: O(t²) work overall. With a cache you store each layer's K and V for past tokens and
only compute the new token's Q/K/V: each step is O(t) in attention and O(1) in the MLP.
**Size here:** 30 layers × 2 (K,V) × 3 KV heads × 64 dim × 4 bytes (fp32) = **≈ 46 KB per token**; a ~100-token prompt ≈ 4.6 MB. GQA (3 KV heads instead of 9) cuts that 3×.
Mask/position details: `attention_mask` grows by one column per step (length = past + current); `position_ids` increments from the last position.

## Prefill vs decode (why latency has two numbers)
* **Prefill** is compute-bound (many tokens at once) — measured ≈ 90–130 ms for ~100 tokens.
* **Decode** is memory-bandwidth-bound (one token, read all weights) — measured 41 ms/token fp32 vs 11.7 ms/token with the q4 decoder: quantisation helps *decode* most, because fewer bytes are read per token.
* **Vision encoder** is the single biggest fixed cost (≈ 1.1 s fp32 here) → cache it (below) and avoid sending many crops.

## Stop tokens — a real gotcha
`text_config.eos_token_id` is **2**, but the model ends turns with `<end_of_utterance>` = **49279** (`generation_config.json`). Stopping only on 2 would generate until
`max_new_tokens`. The code collects stop ids from `text_config`, `config`, `generation_config` and the tokenizer.

## Vision-feature cache (agent-level speed-up)
The agent asks several short questions about the same crop. Pixels do not change, only the text. `SmolVlmOnnx._vision_features` hashes `pixel_values` (blake2b) and reuses the last features.
Measured on a 2-object, 3-questions-each run: **vision encoder ran 2× for 6 questions** (4 cache hits). Disable with `vlm.cache_image_features: false`.
Single-entry cache is intentional: the access pattern is “same crop N times in a row”; a bigger cache would cost RAM for no gain.

## Greedy decoding
`argmax` → deterministic → reproducible tests and benchmarks. Sampling (temperature/top-p) is a one-line change in `_generate` if you want variety; for extraction-style questions greedy is the right default.

## Things you can say you debugged / verified
* `image_splitting=False` (set on the processor): the model's own preprocessor config has splitting **on**; for a big image that multiplies image tokens (global + tiles). Off = 64 image tokens → much cheaper.
* Casting inputs to the session's dtype (`OrtSession.run`) so fp16 variants would not crash on fp32 feeds.
* Reading KV shape from the **ONNX input metadata** rather than hard-coding layer/head counts → the loop works for other idefics3-style exports.

## Not covered (be upfront)
Batching >1, streaming tokens, sampling, a C++ port of this loop (needs a C++ tokenizer + processor — that is why the C++ runtime covers the detector only).
