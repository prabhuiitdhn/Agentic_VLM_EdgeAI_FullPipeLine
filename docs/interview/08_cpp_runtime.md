# 08 — C++ runtime

Folder: `cpp/`. Instructions to build: [cpp/README.md](../../cpp/README.md).

## What is in C++ and why only that
| Piece | File | In C++ because |
|---|---|---|
| Letterbox geometry | `include/edgevlm/letterbox.hpp` | hot path, pure math |
| YOLO decode + NMS | `include/edgevlm/postprocess.hpp` | hot path, pure math |
| Detector interface | `include/edgevlm/detector.hpp` (`IDetector`) | the seam for other runtimes |
| ONNX Runtime detector | `include/edgevlm/ort_yolo_detector.hpp`, `src/ort_yolo_detector.cpp` | the deployable binary |
| CLI | `src/main.cpp` → `edgevlm_detect` | JSON on stdout = contract with Python |

The VLM stays in Python: it needs a tokenizer + the idefics3 image processor (image splitting, resizing, normalisation), which are large to re-implement correctly in C++.
The detector is the part that runs on every frame, so it is the part worth making lean. This is a **split-compute design**, and you can defend it.

## Design points (OOP in C++)
* `IDetector` abstract class; `OrtYoloDetector final` implements it. Constructor does all loading (RAII); no manual cleanup.
* **Header-only, dependency-free logic** (`types/letterbox/postprocess.hpp`) → unit-testable with just a compiler (CMake target `test_postprocess`).
* **No per-frame allocation** of the input tensor: `blob_` is a reused member `std::vector<float>`.
* `Ort::Session` kept in a `unique_ptr`; paths via `std::filesystem::path::c_str()` so Windows (`wchar_t`) and Linux (`char`) both work.
* Timings (`pre/infer/post`) are measured per call and exposed (`last_timings()`), and `--bench N` reports mean/p50/p95.

## Parity with Python (how you keep two implementations honest)
Same algorithms and tests on both sides; same rounding (`std::nearbyint` ≈ Python `round`). The C++ test caught a layout-detection bug during the port (Finding 6).
Next step to make parity airtight: a golden-file test — Python writes `(input tensor → expected detections)` JSON, C++ test reads and compares.

## Status (honest)
* ✅ Logic tests compile and pass with MSVC 14.16 (`/std:c++17`): letterbox mapping, both tensor layouts, YOLOv5 objectness, error path, NMS, class-aware NMS.
* ⏳ `edgevlm_detect` (ONNX Runtime + OpenCV) is written but **not built yet** on this machine — the ONNX Runtime C++ SDK and OpenCV C++ SDK are not installed. cpp/README.md has the exact steps.

## Python ↔ C++ process boundary (`detection/cpp_cli.py`)
Per call: write PNG to a temp dir → run the binary → parse JSON. Simple and robust, **but** process start + PNG encode cost per frame. Fine for the agent (the detector runs a few times per request).
For video at frame rate: long-running server mode (stdin/stdout or a socket), shared memory, or a pybind11 module. Mention this trade-off proactively.

## Likely C++ questions
* *Why `final` / virtual destructor on `IDetector`?* Safe deletion through base pointer; `final` allows devirtualisation.
* *How do you avoid copies of the image?* `cv::Mat` is ref-counted; the blob is filled directly from the canvas; `Ort::Value::CreateTensor` wraps the existing buffer (no copy).
* *Thread safety?* One detector instance per thread; `Ort::Session::Run` is thread-safe but `blob_` is shared state here, so not safe to call `detect` concurrently on one instance.
* *Why `std::stable_sort` in NMS?* Deterministic tie-breaking → same output across platforms.
