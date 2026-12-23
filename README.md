# EdgeVLM — Agentic VLM + Object Detection for tiny devices

Tell it what to look for in plain English; it **detects** the objects, then an **agent** decides what to
ask a small **vision-language model** (SmolVLM-256M) about each one, and returns a structured report.
Everything runs **locally on ONNX Runtime** (Python), and the detector also has a **C++ runtime** for edge boards.

```
"Find the cups and describe their color and condition"
        │
        ▼
  GoalParser ──► Task(targets=[cup], aspects=[color, condition])
        │
        ▼                         ┌───────────── Agent loop (plan → act → observe) ─────────────┐
   RulePlanner ─ next action ───► │ detect → (lower conf / tile / scene fallback) → select      │
        ▲                         │ → describe_object (short VLM questions) → finish            │
        └──── observation ◄────── └──────────────────────────────────────────────────────────────┘
                                          │                      │
                                  YOLO (ONNX Runtime        SmolVLM-256M (3 ONNX models,
                                  Python or C++)            KV-cache decode loop)
```

> Interview prep notes live in [docs/interview/](docs/interview/00_index.md) (including a **40-question
> [questionnaire](docs/interview/11_questionnaire.md)**). Measured numbers are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
> **Diagrams:** open [blockgram.drawio](blockgram.drawio) in VS Code (Draw.io extension) or app.diagrams.net — 8 pages:
> end-to-end pipeline · agent loop · VLM on ONNX Runtime · edge deployment · approach comparison · measured comparison · role-fit map · OOP structure.
> Ready-to-view **high-resolution PNGs** (≈3300 px wide) are in [docs/diagrams/](docs/diagrams/) — regenerate with `python scripts\export_blockgram_png.py`.
> **Career:** [docs/career/JOB_SEARCH_PLAN.md](docs/career/JOB_SEARCH_PLAN.md) (live openings + 4-week plan). Read these after you have run the project once.

---

## 0. What you need

| Item | Status on this machine |
|---|---|
| Python env **Marigold** (conda) — Python 3.10, onnxruntime, opencv, pydantic, transformers, pytest | ✅ already installed, **no new env needed** |
| SmolVLM-256M ONNX folder: `models\vlm\SmolVLM-256M-Instruct` (inside this project) | ✅ present |
| A detector `.onnx` at `models\detector\yolox_tiny.onnx` (YOLOX-tiny, Apache-2.0) | ❌ one command fetches it (step 4) |
| C++ build tools (CMake + a compiler) | ✅ CMake + MSVC found; ONNX Runtime & OpenCV **C++ SDKs** are needed only for the C++ binary (step 9) |

Only step 4 downloads anything (the detector, from the public YOLOX GitHub release). Hugging Face is not used. The VLM is loaded in offline mode (`HF_HUB_OFFLINE=1`, `local_files_only=True`).

## 1. Open a terminal in the project

```powershell
cd D:\innovation\FDE_agenticVLM
```

## 2. Use the Marigold interpreter

Either activate it:
```powershell
conda activate Marigold
python --version        # Python 3.10.x
```
or call it directly (works without activating; replace `python` with this in every command below):
```powershell
& "$env:USERPROFILE\anaconda3\envs\Marigold\python.exe" --version
```

## 3. Check the setup (the “doctor”)

```powershell
python -m edgevlm doctor
```
Every line is `[OK]`, `[WARN]` or `[FAIL]` with a `fix:` hint. Right now the only expected `FAIL` is the missing
detector model (step 4). To also **load the models and time one inference**: `python -m edgevlm doctor --probe`.

## 4. Add the detector model (one-time)

The agent uses **YOLOX** (Apache-2.0, so it is safe to ship; Ultralytics YOLOv5/v8/v11 are AGPL-3.0). One command downloads and verifies it:

```powershell
python scripts\fetch_detector.py        # -> models\detector\yolox_tiny.onnx (416 px, ~19 MB) and yolox_s.onnx (640 px)
```

Measured on this CPU: YOLOX-tiny ~18-22 ms per frame (ONNX Runtime). The decoder for the YOLOX output layout and the BGR 0-255 preprocessing are built in
(`detector.output_format: yolox`, `detector.preprocess: bgr255` in `configs/default.yaml`). YOLOv5 / v8 / v11 / NMS-free exports are still auto-detected if you prefer them.
Using a custom-trained model? Put one class name per line in a text file and set `detector.labels_path` in the config.
Run `python -m edgevlm doctor` again: it should now say `READY`.

## 5. Test the VLM alone (works today, no detector needed)

Any photo or screenshot will do. `--crop x1,y1,x2,y2` cuts a region first (this is exactly what the agent does per object).
```powershell
python -m edgevlm describe --image path\to\photo.jpg --prompt "Describe this image in one sentence."
python -m edgevlm describe --image path\to\photo.jpg --crop 40,60,320,380 --prompt "What is the main color of this object? Answer in one word." --max-new-tokens 6
```
You get the answer plus a per-stage latency table (vision encoder / prefill / decode per token).

## 6. Run the full agent on one image

```powershell
python -m edgevlm run --image path\to\photo.jpg --prompt "Find the cups and describe their color and condition"
```
Output: the parsed task, the **agent trace** (every plan→act→observe step), the final summary, a latency table, and
files in `outputs\` (`<name>.json` with everything, `<name>.png` with boxes drawn).

Things to try (each exercises a different agent behaviour):

| Prompt | What the agent does |
|---|---|
| `Find the cups and describe their color` | detect → select → describe → finish |
| `Find the bottle` (object barely visible) | first detect finds nothing → **lowers the confidence** and retries |
| `Find the screwdriver` | not in the detector's vocabulary → **falls back to asking the VLM** about the whole image |
| `Find people and cars, describe where they are` | `where` = *position*, computed from the box (no VLM call) |

Useful switches: `--variant _q4` (override VLM precision), `--llm-planner` (let the LLM choose among legal actions),
`--no-cache`, `--config configs\tiny_device.yaml`.

## 6b. Your sample images (`D:\innovation\Staff_VLM\inference_c++\input_images`)

Two real street photos are there (`image_1.jpg` pedestrians on a crossing, `image_2.jpg` cars + a pedestrian).

**Once the detector model exists (step 4)** — the real full pipeline:
```powershell
python -m edgevlm run --image "D:\innovation\Staff_VLM\inference_c++\input_images\image_1.jpg" --prompt "Find the people and describe their color and position"
python -m edgevlm run --image "D:\innovation\Staff_VLM\inference_c++\input_images\image_2.jpg" --prompt "Find the cars and describe their color and position"
```

**Right now (no detector weights on this machine)** — run everything *except* the detector, using boxes I placed by eye
(the script says so in its header; it is a dev check, not a detector):
```powershell
python scripts\vlm_stage_check.py
```
It runs the real agent + real SmolVLM on both photos and writes annotated images to `outputs\real_image_1.png`, `outputs\real_image_2.png`
(boxes numbered like the summary: `1:person`) plus `outputs\real_image_*.json` (full report with the agent trace).
Sample result (this laptop, CPU): image_1 → 4 people described in ≈ 6.1 s; image_2 → 3 cars in ≈ 4.9 s;
e.g. “A man in white shirt walking on the street [color: White]”, “A yellow car [color: Yellow]”.

Also works without any detector — the open-vocabulary fallback on a real photo:
```powershell
python -m edgevlm describe --image "D:\innovation\Staff_VLM\inference_c++\input_images\image_2.jpg" --prompt "What color are the stripes on the road? Answer in one word."
```

## 7. Video / many frames — see the VLM calls saved

```powershell
python -m edgevlm video --source path\to\video.mp4 --prompt "find the cars" --every 5 --max-frames 40
```
Prints per-frame VLM calls / cache hits and the **% of VLM calls saved** by the object memory (tracker + crop signature).

## 8. Benchmark (latency per stage)

```powershell
python -m edgevlm benchmark --image path\to\photo.jpg --iters 10
```
Writes `outputs\benchmark_<time>.json` with the environment, config and p50/p95 per stage — paste it into
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) when you measure a new device.

## 9. C++ runtime (detector for edge boards)

Full instructions: [cpp/README.md](cpp/README.md). Two steps:
1. **Logic tests** (letterbox, decoding, NMS — need only a compiler; already verified here).
2. **`edgevlm_detect` binary** (needs the ONNX Runtime + OpenCV C++ SDKs). Then use it from Python with
   `--detector cpp_cli` and `detector.cpp_executable` in the config.

## 10. Run the tests

```powershell
python -m pytest
```
Unit tests need no model files. `tests\test_real_vlm.py` runs against **your real SmolVLM files** and is skipped automatically
if they are missing. (The detector tests use a tiny synthetic ONNX graph built in memory — test-only, never used by the product.)

---

## Project map

```
edgevlm/                      Python package (all product code)
  core/        types.py  interfaces.py (ABCs)  registry.py (factory)  config.py (pydantic)  errors.py
  runtime/     ort_session.py (one ONNX Runtime wrapper)  profiler.py (per-stage latency)
  detection/   preprocess.py  postprocess.py  yolo_onnx.py  cpp_cli.py  tiling.py  label_resolver.py
  vlm/         smolvlm_onnx.py (3 sessions + KV-cache loop)  prompts.py  answers.py
  agent/       goal.py  planner.py  tools.py  agent.py  state.py  memory.py  tracker.py  policy.py  geometry.py
  pipeline/    factory.py (composition root)  report.py  video.py
  cli.py       doctor | describe | run | video | benchmark
cpp/           C++17 detector runtime (ONNX Runtime + OpenCV) + dependency-free logic tests
configs/       default.yaml (desktop)   tiny_device.yaml (small board)
scripts/       quantize_detector.py (INT8 detector) · vlm_stage_check.py (real photos, hand boxes)
               make_blockgram.py + drawio_lib.py + blockgram_pages.py (regenerate blockgram.drawio) · find_jobs.py (live openings)
tests/         pytest suite (+ doubles.py: test-only stand-ins)
docs/          BENCHMARKS.md   interview/ (notes + questionnaire)   career/ (job-search plan, live roles CSV)
blockgram.drawio   8-page diagram set (regenerate with: python scripts\make_blockgram.py)
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ONNX model not found ... yolox_tiny.onnx` | Step 4: `python scripts\fetch_detector.py`. |
| `Cannot infer YOLO layout: 84 channels but the label list has N classes` | `labels_path` does not match the model's class count. |
| `Image-token mismatch` | `vlm.image_splitting` / preprocessor config differs from the exported model. Keep `image_splitting: false`. |
| `NOT_IMPLEMENTED ... ConvInteger` or `Exception during initialization` for a VLM file | You picked a quantised **vision** encoder the CPU provider cannot run (`_int8`, `_fp16`, `_q4f16`). Use `vision_variant: ""` (or `_q4`). |
| VLM takes ~10 s to load | Normal for fp32 (it loads 1 GB). The default config uses int8/q4 parts for embed/decoder (≈2 s). |
| Many `torchvision`/`kwargs` warnings | Harmless transformers import noise; the project silences what it can. |
| `describe` answers are odd | It is a 256M-parameter model. See [docs/interview/06_experiments_and_findings.md](docs/interview/06_experiments_and_findings.md) for what it can and cannot do. |
