# 01 — Architecture & data flow

## One request, step by step

Request: `find the cups and describe their color and condition` + an image.

| # | Stage | Code | What happens | Typical cost (measured, see BENCHMARKS) |
|---|---|---|---|---|
| 1 | Goal parsing | `agent/goal.py` `RuleGoalParser` | Regex extracts noun phrases after “find”, `LabelResolver` maps *cups* → `cup` (plural/synonym/fuzzy). Aspects `color`, `condition` found by keywords. Unknown nouns go to `Task.unresolved`. | microseconds, no model |
| 2 | Plan | `agent/planner.py` `RulePlanner` | State machine returns the next `Action` from `AgentState`. | microseconds |
| 3 | Detect | `detection/yolo_onnx.py` | letterbox → NCHW float → ONNX Runtime → decode → per-class NMS → map back to image pixels | detector-dependent |
| 4 | Reflect | planner | 0 detections? → retry at `retry_conf_floor`; still 0 and image is large? → tiled detection; still 0 → ask the VLM about the whole image; else finish | — |
| 5 | Select | `agent/policy.py`, `tracker.py` | tracker gives stable IDs; `TopKAreaPolicy` keeps top-k by `score × sqrt(area/image_area)` | µs |
| 6 | Describe | `agent/tools.py` `DescribeObjectTool` | tight crop (padding 0, measured) → memory lookup → else one *VLM visit*: caption + 1 short question per aspect | vision ≈1.1 s once per crop, then ≈120 ms prefill + ≈12 ms/token |
| 7 | Finish | `FinishTool` | compose summary; the `RunReport` (JSON) holds detections, descriptions, **agent trace**, metrics | — |

## Layers (dependencies point downward only)

```
cli.py  ─────────────────────────────────────────────┐
pipeline/factory.py   (composition root: the only place that names concrete classes)
agent/    PerceptionAgent, Planner, Tools, Memory, Tracker, Policy      ← knows ONLY core/interfaces
detection/  YoloOnnxDetector, CppCliDetector      vlm/  SmolVlmOnnx, prompts, answers
runtime/  OrtSession, Profiler
core/     types, interfaces (ABCs), registry, config, errors
```

## Data contracts (open `core/types.py`)

`BBox` → `Detection(label, class_id, score, track_id)` → `ObjectDescription(summary, attributes, matches_query, valid, from_cache)`
→ `RunReport(task, detections, descriptions, steps, final_summary, metrics)`.
Images are **BGR uint8 HxWx3** everywhere (OpenCV convention); boxes are absolute pixels in the original image.

## Why “split compute”?

* **Hot path** (every frame): detector. Small, fast, deterministic → can be C++ / vendor runtime.
* **Cold path** (rarely, only on selected crops): VLM + agent logic. Big, slow, flexible → Python.
* The agent decides *when* to pay for the cold path (top-k, memory, budget). That is the whole latency story.

## Failure modes designed in

| Failure | Handling | Where |
|---|---|---|
| Detector sees nothing | lower conf → tile → VLM scene fallback → graceful finish | `RulePlanner.legal_actions` |
| User asks for something not in the vocabulary | `unresolved` → VLM scene question | `goal.py`, planner |
| VLM caption is junk (“Person.”) | `valid_caption` check → retry with explicit prompt → flag `valid=False`, never cached | `tools.py`, `memory.py` |
| Too many objects | `top_k`, `min_box_area_px`, `max_vlm_calls`, `time_budget_ms` | `config.py` |
| Planner loops / unknown tool | repeat guard, unknown tool = failed observation, forced `finish` | `agent.py` |
| Model files missing | `ModelFileError` with the exact path and `doctor` hint | `ort_session.py` |
