# Finding: the KV-cache layout of the static decoder (right-padded vs left-padded)

**Status: MEASURED on the ONNX files in `models/vlm/SmolVLM-256M-Instruct/onnx/` (fp32 and q4 decoder). Not yet checked on the board.**

## What I found

The Python port first slid a **left-padded** KV window by one slot per token (the convention of the C++ reference wrapper). Run against the
real ONNX decoder, the answer was wrong. Debugging, step by step:

| Experiment (same embeddings, fp32 decoder) | Result |
|---|---|
| batched prefill vs one-token-per-run **without** padding | logits equal to 4e-5 → the token-by-token design is correct |
| fixed 256-slot window, left-padded (C++ convention) | logits differ by 13–27 from step 1 on → wrong |
| where does the graph write the new key? | at index `sum(attention_mask) − 1` (step 0 → slot 0, step 1 → slot 1, …) |

So this graph expects a **right-padded** cache: valid past tokens first, the new token appended right after them, `attention_mask` = ones for the
first `past_len + 1` slots, and `present.*` returned as the full cache `[1, kv, max_past+1, hd]` with the new row already in place.
The window update is therefore `past ← present[:, :, :max_past, :]` (no slide).

With `kv_layout: right_padded` the emulated pipeline answers `'red.'`, identical to the reference VLM (`amba/tests/test_parity.py`).

## What it means for the board code

* If your flexibin was compiled **from these ONNX graphs**, the compiled graph keeps the same write-at-`sum(mask)−1` behaviour, and a left-padded
  slide (as in the C++ `UpdateKv()`) would misplace tokens. Check this on the board: run the first decoder step, dump `present.0.key`, and see
  which slot holds the non-zero row (slot 0 → right-padded).
* If your flexibin graph was rewritten (for example to use a circular / partial buffer), the convention may differ: set
  `geometry.kv_layout: left_padded` in `config/amba_vlm.yaml` and verify the same way.
* `kv_layout` is one config line; nothing else in the code depends on it.

## Why this matters in an interview

A port is only as good as its parity test. The host-side logic looked right (fake-model tests passed), and only a comparison against the real
model exposed a layout assumption. "I compared logits step by step until the first divergence, then located where the graph writes the new key"
is the kind of debugging story a staff-level interviewer wants.
