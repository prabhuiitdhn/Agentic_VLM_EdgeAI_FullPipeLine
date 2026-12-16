# 07 — Edge deployment & quantization

## The levers (what you tune on a tiny device) and where they live
| Lever | Config / code | Effect | Evidence in this project |
|---|---|---|---|
| Precision per model part | `vlm.vision_variant / embed_variant / decoder_variant` | load time, RAM, decode speed | Finding 4: B = 5.5× load, 3.5× decode |
| Threads | `runtime.intra_op_threads`, `inter_op_threads` | speed vs. leaving cores for other tasks | `tiny_device.yaml` uses 2 |
| Graph optimisation | `runtime.graph_optimization` (`all` = ORT_ENABLE_ALL) | fused ops | default `all` |
| Execution provider | `runtime.providers` (falls back to CPU if unavailable) | CPU → TensorRT/CUDA/NNAPI/… | `OrtSession` filters to *available* providers and logs the drop |
| Memory pattern / arena | `runtime.enable_mem_pattern` | fewer allocations | on |
| Image tokens | `vlm.image_splitting=false`, crop size | prefill length + vision cost | 64 tokens/crop |
| Output length | per-question `max_new_tokens` | decode cost | answers ≤ 3–16 tokens |
| How often the VLM is called | `top_k`, `max_vlm_calls`, memory, tracker | the biggest lever | 05/06 |
| Detector input size/precision | `detector.input_size`, `scripts/quantize_detector.py` | detector latency | script ready; **not measured** (no detector weights) |

## Quantization vocabulary (be exact)
* **Dynamic quantisation**: weights int8 offline, activations quantised at runtime. No calibration data. Good for MatMul/Linear-heavy nets (transformers); often **not** faster for convs.
* **Static quantisation (QDQ)**: weights *and* activations quantised using ranges from **calibration data** → needs representative images (`scripts/quantize_detector.py` feeds *letterboxed* images so ranges match deployment preprocessing).
* **q4 / bnb4 (4-bit weight-only)**: weights stored in 4 bits, dequantised on the fly; saves memory/bandwidth; speed depends on kernel support (`MatMulNBits` fast on this CPU; `bnb4` slow — measured).
* **fp16**: half the bytes; needs hardware/EP support (failed to initialise on the CPU provider here).
* **Why decode benefits most**: decode is memory-bound (read all weights per token) → fewer weight bytes ⇒ faster. Prefill is compute-bound ⇒ less benefit.

## Always check
1. *Does it load and run on the target EP?* (Finding 3 — `ConvInteger` missing.)
2. *Latency per stage*, not just end-to-end (`Profiler`).
3. *Accuracy delta* on your task (colour test only so far — extend before claiming “no loss”).
4. *Warm vs cold*: first inference includes lazy init; `warmup()` exists for benchmarks.
5. *Memory*: process RSS and peak (add `psutil` sampling when benchmarking on a device).

## Tiny-device checklist (Raspberry Pi / Jetson-class)
1. Start with `configs/tiny_device.yaml`; measure; then tune threads.
2. Jetson: `providers: [TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider]` with an `onnxruntime-gpu` build for JetPack; fp16 vision encoder becomes viable there (it failed on CPU).
3. Detector → C++ binary (`--detector cpp_cli`) to avoid Python overhead on the hot path; or call the C++ library directly later.
4. Keep the VLM off the hot path: top-k, memory, small `max_new_tokens`.
5. Thermal throttling: benchmark for minutes, not seconds.
6. Disk/RAM: the fp32 VLM files are ≈ 0.98 GB (357 + 108 + 516 MB); config B loads ≈ 0.47 GB (357 + 27 + 83 MB) — the vision encoder is now the largest part.

## Automotive SoC story (use carefully)
Production automotive SoCs usually run **vendor-compiled models** (offline converter → proprietary binary) instead of ONNX Runtime. In this project that is the `IDetector` seam
(`cpp/include/edgevlm/detector.hpp`): a vendor-SDK runner would be one more subclass. **This project does not contain or use any vendor SDK code, and you should not claim
Ambarella deployment for it.** Your *separate* professional experience (ONNX conversion, INT8, latency tuning on a real SoC) is the credibility; this project shows you can build the surrounding system.
Do not publish confidential details of employer work (models, datasets, toolchain specifics).

## What to say when asked “what would you do on real hardware next?”
Measure the same table (BENCHMARKS.md) on the device; profile where time goes (vision encoder first); try provider-specific fp16/int8 for the vision encoder with calibration;
shrink input resolution; consider an NPU-friendly vision backbone; move the detector to the vendor runtime; add power measurements.
