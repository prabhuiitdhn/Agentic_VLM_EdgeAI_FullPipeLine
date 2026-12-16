# 03 — Detector pipeline (and C++ parity)

Files: `detection/preprocess.py`, `detection/postprocess.py`, `detection/yolo_onnx.py`, `detection/tiling.py`, `detection/label_resolver.py`;
C++ twins: `cpp/include/edgevlm/letterbox.hpp`, `postprocess.hpp`.

## Letterbox
Resize keeping aspect ratio (`scale = min(S/w, S/h)`), pad to S×S with value 114, remember `(scale, pad_x, pad_y)`.
Inverse: `x_orig = (x_model − pad_x) / scale`, then clip to the image. **Bug class to know:** forgetting the padding offset
shifts boxes on non-square images — there is a test with 1280×720 (scale 0.5, pad_y 140) in Python *and* C++.
Rounding: Python `round` is banker's; C++ uses `std::nearbyint` (default mode = half-to-even) so both sides agree to the pixel.

## YOLO output layouts (`decode_yolo`)
| Export | Shape | Meaning |
|---|---|---|
| YOLOv8 / v11 | `(1, 4+nc, N)` (or transposed) | cx,cy,w,h + class scores; **no objectness** |
| YOLOv5 | `(1, N, 5+nc)` | adds objectness; score = obj × class |
| NMS-free (end-to-end) | `(1, M, 6)` | x1,y1,x2,y2,score,class — NMS already done |

Auto-detection uses the **number of labels** to tell `4+nc` from `5+nc`; a mismatch raises an error that tells you to check `labels_path`
(a classic silent-failure source: wrong class list = plausible-looking wrong labels).

## NMS
Greedy: sort by score, keep best, drop boxes with IoU > threshold. Per-class via the *offset trick*: add `class_id × (max_coord+1)` to boxes so
different classes can never overlap, then run one NMS. O(N²) worst case; fine after the confidence filter (decode filters first, which
cuts 8400 anchors to a handful).

## Why conf filter before NMS
8400 candidates × NMS is wasteful and gives different results (low-score boxes can suppress nothing, but cost time). Filter first.

## Tiling (`tiling.py`)
For small objects in large frames: overlapping tiles (`overlap` 20 %), detect per tile, shift boxes, one more NMS to merge duplicates in overlaps.
Cost: N× inference. It is only a **fallback after reflection**, never the default.

## Label resolution (`label_resolver.py`)
exact → synonym table → plural (`cups`→`cup`) → last word (“red coffee mug”→`mug`→`cup`) → fuzzy (difflib ≥ 0.8). Anything unmapped is reported as
*unresolved* so the agent can fall back to the VLM rather than silently searching for nothing. Limitation (say it): a closed-vocabulary detector can't find
novel objects; open-vocabulary detectors (YOLO-World, Grounding-DINO) are the upgrade path, behind the same `Detector` interface.

## Python ↔ C++ parity
Same algorithms, same rounding, same tests. Python tests: `tests/test_postprocess.py`. C++ tests: `cpp/tests/test_postprocess.cpp` (compiled and passing).
The C++ test **caught a real porting bug** (channels-last tensors were transposed) — a good story about why you test the port, not just the original.

## What is *not* proven yet
No real YOLO weights were on this machine, so detection quality/latency on real images is unmeasured. The ONNX Runtime path itself *is* exercised
by `tests/test_yolo_onnx.py` using a synthetic ONNX graph with a YOLOv8-shaped output (real session, real decode, real NMS).
