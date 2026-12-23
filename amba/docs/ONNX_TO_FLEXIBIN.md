# ONNX → flexibin for a large VLM (concepts + how to use the script)

Companion to `onnx_to_flexibin/onnx_to_flexibin.sh` and `ONNX_to_Flexibin_Guide.pdf`. Written from general knowledge of the Ambarella CVflow ADK
flow; it contains no paths, names or text copied from private documents. **The script has not been run by the author (no SDK available)**:
everything marked **VERIFY** must be checked on your SDK.

![flow](diagrams/flexibin_flow.png)

## 1. The flow

A **flexibin** is the compiled, board-ready container of a network: the DAG of CVflow tasks, its quantised coefficients and the metadata the
runtime needs (tensor names, shapes, formats). The ADK builds it from an ONNX file in one command after you describe the model in a configuration file:

1. FP32 ONNX → 2. freeze shapes → 3. calibration bins → 4. `Makefile.in` → 5. `remoteconfig` (creates the working `demo` dir) → 6. `make cvb` → 7. run directory with the flexibin → 8. simulate (`make ades_cvb`) / run on the board / profile.

![inside make cvb](diagrams/flexibin_inside.png)

Inside `make cvb`: **parser** (ONNX, PyTorch, TF, Caffe …) → **graph / layer optimiser** (DRA picks number formats) → **VAS code** → **VPU compiler** → **CV DAG**.
Pruning and quantisation-aware training (QAT) belong *before* the parser, in your training framework; a QAT model is a good start for fx8.

## 2. Makefile.in: a configuration file in Makefile syntax

It is **not** a Makefile with rules. It is a list of variable assignments the ADK reads; the ADK `include`s its own makefile that holds the rules.

| Syntax | Meaning |
|---|---|
| `VAR = value` | set a variable |
| `VAR += value` | **append**: how several input / output layers are listed (one line each; the n-th `LAYER`, `DIR`, `DF`, `CF`, `DIM` must describe the same n-th input) |
| `# …` | comment |
| `include Makefile.internal_cfg` | pull in the ADK rules; keep it last |

Variable groups, in the order you set them: **general** (ADK path, network name ≤ 22 chars) · **parser** (type = onnx, the file) · **quantisation / DRA** (mode 2 or 3, options such as `act-force-fp16,coeff-force-fp16`) ·
**test I/O** (input layer names, bin directories, data format, colour format, dimensions, output layers) · **framework** (CVflow framework dir, CVAPI version) · **superdag** (type 7 = plain raw buffer) · **advanced** (graph surgery, custom nodes, json pre/post-processing, metadata, protection).

### Data format and dimensions (the two things people get wrong)

| You have | Data format (`sign,datasize,expoffset,expbits`) |
|---|---|
| uint8 | `0,0,0,0` |
| int8 | `1,0,0,0` |
| int32 | `1,2,0,0` |
| float16 | `1,1,0,4` |
| float32 | `1,2,0,7` |

* **There is no 64-bit integer.** The script adds `Cast` nodes: the graph exposes int32 inputs (token ids, masks, positions) and uint8 for bool, and casts back inside. Set `dtypes` in `config/amba_vlm.yaml` to match (int32).
* Dimensions are always 4-D **P,D,H,W**: drop leading ones from 5-D shapes, left-pad short shapes with ones. `[1,1,3,512,512] → 1,3,512,512`, `[1,1] → 1,1,1,1`, `[1,257] → 1,1,1,257`. The script derives this from the frozen ONNX.
* Colour format `2` (binary) = feed the file as is: correct for a VLM, whose "image" is already a normalised tensor.

## 3. The target SoC and why memory traffic matters

![soc](diagrams/flexibin_soc.png)

CVflow can **stream** several layers without DRAM access, holding results in **partial buffers** on-chip. That helps intermediate activations, **not the KV cache**, which persists across runs:

| Quantity (fp32, DERIVED) | Value |
|---|---|
| one KV tensor `[1,3,256,64]` | 196,608 B |
| 60 tensors (30 layers × key/value) | **11.8 MB read per decoder step**, ~11.8 MB written back |
| prompt of 86 tokens (one token per run) | **≈ 1.0 GB read + 1.0 GB written** |

Levers to evaluate on the board: fp16 KV (halves it), fewer image tokens / shorter prompt, a smaller window, fewer or merged cache tensors, and aliasing the output buffer to the input buffer so the host never copies `past ← present` (VERIFY whether your SDK allows it).

## 4. What changes for a large VLM

![vlm](diagrams/flexibin_vlm.png)

| Problem | Why | What the script / you do |
|---|---|---|
| Dynamic shapes | batch / sequence / cache length are symbolic | freeze every dimension (static window of 256 KV slots, one token per run) |
| Quantised ONNX files | int8 / q4 / bnb4 use ONNX Runtime-specific operators | convert the **FP32** originals; the ADK quantises itself (DRA) |
| Data-dependent ops | vision encoder selects patches with a mask (`NonZero`) | **VERIFY**; remove the mask branch (all ones) or use graph surgery, then pass `FIXED_ONNX_VISION` |
| 63 inputs / 61 outputs | 30 layers × key/value, in and out | generated in a loop; if your ADK limits IO count, pack the KV tensors |
| KV layout | where valid tokens sit in the fixed window | measured: **right-padded** for these graphs (see `KV_LAYOUT_FINDING.md`); verify on the board |
| Calibration | ranges depend on the data | real image + prompt tensors captured from the ORIGINAL graphs |

## 5. Using the script

```bash
export ONNX_DIR=/path/to/onnx            # FP32 originals
export BUB_FWK_DIR=/path/to/ambacv       # CVflow framework dir of your chip + OS
export CALIB_IMAGES=/path/to/images      # 4-16 representative images
export TOKENIZER_JSON=/path/to/tokenizer.json

DRY_RUN=1 ./onnx_to_flexibin.sh all      # read every command first
./onnx_to_flexibin.sh all                # check, freeze, calib, config, build, collect
./onnx_to_flexibin.sh sim --only decoder # optional ADES simulation
./onnx_to_flexibin.sh prof-gen           # optional: profiling run directory for the board
./onnx_to_flexibin.sh prof-report        # after copying the board's profiling output back
```

| Output | What |
|---|---|
| `work/fixed/` | frozen ONNX per model |
| `work/calib/<role>/<input>/` | calibration bins |
| `work/<role>/proj/Makefile.in` | generated ADK config |
| `work/<role>/demo/out/` | ADK output incl. the run directory |
| `flexibin_out/*.flexibin` | the three files the board loads (`vision_encoder`, `embed_tokens`, `decoder_model_merged`) |
| `flexibin_out/*_meta/` | shape json: check tensor order and dtypes against `config/amba_vlm.yaml` |

## 6. Verify, simulate, deploy, profile

| Stage | Command | Tells you |
|---|---|---|
| Compile | `make cvb` | does the graph parse, quantise and compile |
| Simulate | `make ades_cvb` (eval mode 0 = bit-exact with hardware, slower; 1 = faster) | numerics without a board |
| Run on board | copy the run directory to the SD card, run its `run.sh` | real outputs to compare with the simulation |
| Profile | `make gen_prof` → run on board → `make layer_profiler` | cycles per layer, DRAM traffic |

Accuracy ladder for a VLM: fp16 everywhere (reference) → compare first-decode-step logits with ONNX Runtime → fx16, then fx8 on the decoder only → check generated text on 20+ prompts, not just logits.
When `make cvb` fails keep the error log and the whole `demo` directory (the vendor will ask for both). Typical causes: unsupported operator (graph surgery / edit the graph), non-static shape, a layer name the parser dislikes, wrong framework path.

## 7. Checklist to carry to the board

- [ ] Python binding: module, class and call names (`sdk.*` in the YAML)
- [ ] Flexibin tensor order and dtypes vs the shape json
- [ ] Does the vision graph parse with the mask branch (`NonZero`)?
- [ ] KV layout: dump `present.0.key` after step 0 (non-zero row at slot 0 = right-padded)
- [ ] Any CMA cache-maintenance calls needed (YAML hooks)
- [ ] Measured vision / prefill / decode times → replace the severity latency placeholders
- [ ] Accuracy of the generated text on a small prompt set, per precision

## 8. Interview angle

* *Why three flexibins?* The vision encoder runs once per crop; embed and decoder run per token; static graphs cannot contain a dynamic loop.
* *Why is prefill slow?* One token per run: ~86 decoder runs for the prompt instead of one batched pass, each moving ~12 MB of KV through DRAM.
* *Why not convert the int8 ONNX?* Runtime-specific operators; the ADK quantises with DRA.
* *How did you validate the port?* Compared logits step by step until the first divergence; found that the graph writes new keys at `sum(mask) − 1`, so the cache is right-padded.
