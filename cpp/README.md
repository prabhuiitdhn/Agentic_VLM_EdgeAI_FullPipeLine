# cpp/ — C++ detector runtime

Two layers, build them in order.

## Step 1 — logic tests (needs only a C++17 compiler) ✅ verified on this machine
Covers letterbox mapping, YOLO decode (both tensor layouts, v5 objectness), error path, NMS.

**Windows (MSVC):** from a *Developer Command Prompt* (or a shell that has run `vcvars64.bat`):
```bat
cd D:\innovation\FDE_agenticVLM\cpp
mkdir build
cl /nologo /std:c++17 /EHsc /W3 /Iinclude tests\test_postprocess.cpp /Fobuild\ /Febuild\test_postprocess.exe
build\test_postprocess.exe
```
Expected last line: `ALL C++ LOGIC TESTS PASSED`.

This machine's compiler lives at `c:\LegacyApp\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat`:
```powershell
cmd /c 'call "c:\LegacyApp\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" && cd /d D:\innovation\FDE_agenticVLM\cpp && cl /nologo /std:c++17 /EHsc /Iinclude tests\test_postprocess.cpp /Fobuild\ /Febuild\test_postprocess.exe && build\test_postprocess.exe'
```
**Linux / Raspberry Pi / Jetson:** `g++ -std=c++17 -O2 -Iinclude tests/test_postprocess.cpp -o build/test_postprocess && ./build/test_postprocess`

## Step 2 — the real detector binary `edgevlm_detect` (needs 2 SDKs)  ⏳ not built yet
1. **ONNX Runtime C/C++ package** — pick the release zip for your OS/arch from the official ONNX Runtime GitHub releases
   (e.g. `onnxruntime-win-x64-<version>.zip`; use a version close to the Python one: `1.23.x`). Unzip anywhere, e.g. `C:\sdk\onnxruntime`.
   It must contain `include\onnxruntime_cxx_api.h` and `lib\onnxruntime.lib/.dll`.
2. **OpenCV C++** (core, imgproc, imgcodecs) — Windows: official release + set `OpenCV_DIR`; Linux/Pi: `sudo apt install libopencv-dev`.
3. Configure and build:
```powershell
cd D:\innovation\FDE_agenticVLM\cpp
cmake -S . -B build -DORT_ROOT=C:/sdk/onnxruntime -DOpenCV_DIR=C:/sdk/opencv/build
cmake --build build --config Release
```
   (Logic-only build, no SDKs: add `-DEDGEVLM_BUILD_RUNTIME=OFF`.)
4. Try it:
```powershell
build\Release\edgevlm_detect.exe --model ..\models\detector\yolov8n.onnx --image path\to\photo.jpg --conf 0.25 --bench 20
```
   Output is one JSON object: image size, `timings_ms`, optional `bench` (mean/p50/p95), and `detections` (`class_id`, `score`, `bbox`).
5. Use it from Python: in your config set
```yaml
detector:
  backend: cpp_cli
  cpp_executable: cpp/build/Release/edgevlm_detect.exe
  model_path: models/detector/yolov8n.onnx
```
   then `python -m edgevlm run --config <that config> ...`.

## Files
```
include/edgevlm/types.hpp            BBox, Detection (no deps)
include/edgevlm/letterbox.hpp        letterbox math + unmap (no deps)
include/edgevlm/postprocess.hpp      decode + NMS + class-aware NMS (no deps)
include/edgevlm/detector.hpp         IDetector interface (OpenCV core)
include/edgevlm/ort_yolo_detector.hpp / src/ort_yolo_detector.cpp   ONNX Runtime implementation
src/main.cpp                         CLI, JSON output
tests/test_postprocess.cpp           dependency-free unit tests
```
Other platforms or runtimes (vendor SDK on an automotive SoC, TensorRT, …) = another `IDetector` subclass; the CLI and Python side stay unchanged.
