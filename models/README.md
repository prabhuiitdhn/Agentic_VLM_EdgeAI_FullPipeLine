# Model files

This project **never downloads** anything. Put your files here or point the config at them.

## VLM (already in place)
`vlm.model_dir` in [configs/default.yaml](../configs/default.yaml) points to
`D:/innovation/Staff_VLM/inference_c++/models/SmolVLM-256M-Instruct`, which must contain:

```
config.json  generation_config.json  preprocessor_config.json  tokenizer.json  tokenizer_config.json ...
onnx/vision_encoder{suffix}.onnx
onnx/embed_tokens{suffix}.onnx
onnx/decoder_model_merged{suffix}.onnx
```
Suffixes available in your folder: `""` (fp32), `_fp16`, `_int8`, `_uint8`, `_quantized`, `_q4`, `_q4f16`, `_bnb4`.
Set them per part with `vision_variant`, `embed_variant`, `decoder_variant` (see measured results in
[docs/BENCHMARKS.md](../docs/BENCHMARKS.md); on the CPU provider only `""`, `_q4`, `_bnb4` vision encoders load).

## Detector (you add this)
```
models/detector/yolov8n.onnx        # exported with:  yolo export model=yolov8n.pt format=onnx imgsz=640
models/detector/yolov8n_int8.onnx   # optional, from scripts/quantize_detector.py (used by configs/tiny_device.yaml)
```
Large model files are not part of the project and should not be committed.
