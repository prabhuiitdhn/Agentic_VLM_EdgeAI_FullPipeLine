# Benchmarks

Only **measured** numbers belong here. Add a new section per device. Reproduce with:
```powershell
python -m edgevlm doctor --probe
python -m edgevlm benchmark --image <photo> --iters 20     # needs the detector model too
python -m edgevlm describe --image <photo> --prompt "Describe this image in one sentence."
```
`benchmark` writes `outputs/benchmark_*.json` (environment + config + per-stage p50/p95).

## Device 1 — dev laptop (CPU only)
Intel Core i7-11850H (8C/16T), 31.7 GB RAM, Windows, Python 3.10.19, onnxruntime 1.23.2 (CPUExecutionProvider), default threads.
Model: SmolVLM-256M-Instruct (your local ONNX files). Scene: 640×480 synthetic image (red square + blue circle), `image_splitting=false` (64 image tokens).
Agent task: 2 detections (scripted detector — no YOLO weights present), 3 questions each (caption, colour, condition), memory disabled, warm.

### VLM precision combinations (agent run, 6 questions, 2 vision-encoder runs)
| Config (vision / embed / decoder) | Load | Vision enc. (mean) | Prefill (mean) | Decode / token (mean) | Agent run | Colours |
|---|---|---|---|---|---|---|
| A fp32 / fp32 / fp32 | 11.7 s | 1077 ms | 111 ms | 41.4 ms | 4986 ms | Red, Blue ✓ |
| **B fp32 / int8 / q4 (default)** | **2.1 s** | 1125 ms | 115 ms | **11.7 ms** | **4479 ms** | Red, Blue ✓ |
| C fp32 / int8 / int8 | 2.0 s | 1274 ms | 87 ms | 19.4 ms | 5368 ms | Red, Blue ✓ |
| D fp32 / int8 / bnb4 | 2.3 s | 1406 ms | 206 ms | 74.7 ms | 8018 ms | Red, Blue ✓ |
| E q4 / int8 / q4 (2 threads, **cold**, not warmed up — not directly comparable) | 1.5 s | 2287 ms | 244 ms | 18.3 ms | 7665 ms | Red, Blue ✓ |

Single `describe` call, fp32 (first measurement): vision 1037 ms, prefill 130 ms, 13 tokens in ≈ 40 ms each, total 1941 ms.

### Which ONNX files run on the CPU provider (ORT 1.23.2)
vision: `""` ✅ `_q4` ✅ `_bnb4` ✅ · `_fp16` ❌ `_int8` ❌(ConvInteger) `_q4f16` ❌ · embed: all ✅ · decoder: all ✅ (`_fp16` slow to load).

### Model sizes on disk
fp32: vision 357 MB, embed 108 MB, decoder 516 MB (≈ 0.98 GB) · config B: 357 + 27 + 83 MB (≈ 0.47 GB).

### Real street photos (`input_images`, tight crops, config B, hand-placed boxes — detector stage excluded)
| Image | Objects described | Agent total | Vision enc. (mean) | Prefill (mean) | Decode / token (mean) |
|---|---|---|---|---|---|
| image_1.jpg (768×384) | 4 people, 2 questions each (caption + colour; position is geometric) | 6129 ms | 1020 ms | 109 ms | 11.9 ms |
| image_2.jpg (540×360) | 3 cars, same questions | 4858 ms | 1081 ms | 94 ms | 12.2 ms |
≈ 1.2–1.5 s per object; the vision encoder is ~70–80 % of it. Quality notes: docs/interview/06 Finding 7.

### Observations
* After precision tuning, the **vision encoder (~1.1 s) is the bottleneck**, then per-crop processor time (~0.2 s).
* Vision-feature cache: 6 questions → 2 encoder runs.
* Colour answers identical across all configs; broader accuracy not yet measured.

## Not yet measured (fill in when available)
| Item | Needs |
|---|---|
| YOLO detector latency (Python ONNX Runtime) | a `yolov8n.onnx` in `models/detector/` |
| YOLO INT8 vs FP32 (latency + mAP/agreement) | `scripts/quantize_detector.py` + calibration images |
| C++ `edgevlm_detect --bench` vs Python | ONNX Runtime + OpenCV C++ SDKs |
| Real-video VLM-call savings | a short video |
| Raspberry Pi / Jetson run of the same table | the device |
| Peak RSS (memory) | add `psutil` sampling in `benchmark` |

## Template for a new device
```
### Device N — <name>
CPU/GPU, RAM, OS, ORT version + providers, threads, power mode.
Detector: <model, size, precision>   VLM config: <vision/embed/decoder variants>
Table: load | vision | prefill | decode/token | detector pre/infer/post | agent total | peak RSS
```
