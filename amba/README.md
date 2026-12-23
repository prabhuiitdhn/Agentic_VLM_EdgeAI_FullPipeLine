# amba — deploying the SmolVLM pipeline on an Ambarella CV board (Python)

A Python port of the C++ `VLMAmbaFwk` wrapper plus a conversion script. It assumes the SDK and its Python binding are installed **on your
board / build server**. **Nothing from the SDK is stored in this repository**; the SDK location and every SDK name are configuration.

```
amba/
├── config/
│   ├── amba_vlm.yaml          board config: sdk.root, binding names, flexibin paths, geometry, dtypes, kv_layout   <- EDIT THIS
│   └── amba_vlm.pc.yaml       PC config: same code, ONNX Runtime emulator instead of the SDK
├── amba_vlm/                  the package (one responsibility per module)
│   ├── config.py              typed YAML config (typos fail at start-up), env overrides, {root} expansion
│   ├── spec.py                tensor table: index -> name / dtype / shape for the 3 flexibins (single source of truth)
│   ├── flexi.py               FlexiBackend interface + PC ONNX emulator
│   ├── sdk.py                 SDK adapter: bootstrap, dynamic import, config-driven calls, buffer -> numpy views
│   ├── host.py                CPU side: image preprocessing, prompt text, tokenizer
│   ├── pipeline.py            VLMAmbaFwk: init -> vision -> prefill (token by token) -> greedy decode
│   ├── severity.py            severity-aware decision policy + latency model
│   └── cli.py                 doctor | run | plan
├── onnx_to_flexibin/
│   └── onnx_to_flexibin.sh    ONE file: ONNX -> flexibin with the CVflow ADK (written, NOT run: no SDK on the author's machine)
│                              subcommands: all | check | freeze | calib | config | build | sim | prof-gen | prof-report | collect
├── docs/                      ONNX_TO_FLEXIBIN.md (concepts), ONNX_to_Flexibin_Guide.pdf, KV_LAYOUT_FINDING.md, diagrams/, make_flexibin_guide.py
└── tests/                     23 tests (fake backends, fake SDK binding, real-model parity)
```

## Where do I give the SDK path? (only here, never in the code)

| What | Where | Example |
|---|---|---|
| SDK install dir | `sdk.root` in `config/amba_vlm.yaml`, or `export AMBA_SDK_ROOT=...` | `/opt/amba/sdk` |
| Folder that contains the Python binding | `sdk.python_paths` (`{root}` is expanded) | `["{root}/python"]` |
| Binding module / classes / call names | `sdk.python_module`, `class_name`, `cfg_class_name`, `api.*`, `cfg_fields.*` | defaults mirror the C++ names |
| Trigger-mode enum | `sdk.run_mode_owner`, `sdk.run_mode` (`run_mode_fallback_value` if not exposed) | `FD_TGR_MODE_BLOCK` |
| Flexibins + tokenizer | `paths.*` or `VLM_FLEXIBIN_VISION/_EMBED/_DECODER`, `VLM_TOKENIZER_JSON` | `/mnt/sd/vlm/...` |
| Which backend | `backend: auto|sdk|onnx_emulator` or `AMBA_VLM_BACKEND` | `sdk` |

Precedence for paths (same as the C++ wrapper): environment variable > `set_paths()` > YAML.

## Run

```bash
# 1. on the board
python -m amba_vlm --config config/amba_vlm.yaml doctor      # SDK importable? files present?
python -m amba_vlm --config config/amba_vlm.yaml run --image crop.jpg --question "What color is the object?"
python -m amba_vlm plan                                       # severity -> action table (latency numbers are placeholders until measured)

# 2. on the PC (no SDK): same code, ONNX Runtime stands in for the flexibins
python -m amba_vlm --config config/amba_vlm.pc.yaml run --image crop.jpg --question "What color is the object?"
```

```python
from amba_vlm import VLMAmbaFwk, load_config
fwk = VLMAmbaFwk(load_config("config/amba_vlm.yaml"))        # C++ names also work: VLM_AmbaInit(), VLM_Amba_Main(), GetText()
assert fwk.vlm_amba_init() == 0
rc = fwk.vlm_amba_main(image_rgb, "Describe this object.", max_new_tokens=24)
print(rc, fwk.get_text(), fwk.stats)                          # stats: vision_ms, prefill_ms, decode_ms, tokens
```

Return codes: `0` ok · `1` init/tokenizer · `2` prompt too long · `3` too many `<image>` tokens · `4` no logits · `5` position out of range for an int8 dtype · other = SDK code.

## How it works (the three flexibins)

| Step | Where | What |
|---|---|---|
| A. init | `pipeline.vlm_amba_init` | resolve paths → `AmbaFlexiInit` for vision, embed, decoder (batch 1, `alloc_input`) → tokenizer + 2 special ids |
| B1 vision | `_run_vision` | RGB → 512×512 Lanczos → `(x/255−0.5)/0.5` → CHW float → input buffer (+ all-ones mask) → run → features `[64×576]` |
| B2 prompt | `host.build_prompt` | 64 `<image>` placeholders + question → ids (matches the Hugging Face processor exactly: tested) |
| B3–B4 prefill | `_decoder_step` | **one token per decoder run**: `<image>` slots take a feature row, others go through the embed flexibin |
| B5 decode | `vlm_amba_main` | greedy argmax → embed → decoder step … until `<end_of_utterance>` |
| KV window | `_update_kv` | fixed `max_past` slots; layout set by `geometry.kv_layout` (**read `docs/KV_LAYOUT_FINDING.md`**) |

Latency consequence of the static graph: the prompt (~86 tokens here) costs ~86 decoder runs, so **prefill dominates** (measured on a PC: vision ≈ 1.2 s, prefill ≈ 1.5 s, decode ≈ 10 ms/token).

## Severity-aware decisions (`severity.py`)

`CRITICAL` acts on the detector at once and never waits for the VLM; `HIGH` gets a short token-capped VLM answer inside a tight budget;
`MEDIUM` and `LOW` get longer answers or are deferred. The planner estimates VLM cost from a latency model (**placeholders until measured on
the board**, then learned from every run by exponential moving average) and picks the largest token budget that fits, otherwise falls back to the detector with the reason.

## Converting ONNX to flexibin

`onnx_to_flexibin/onnx_to_flexibin.sh` (see the PDF in `docs/` for the concepts). Not run by the author. First step on your server: `DRY_RUN=1 ./onnx_to_flexibin.sh all` to read every command it would execute.
Items to verify are marked `VERIFY` in the script header (vision `NonZero`, int64 inputs, 63/61 IO tensors, dotted tensor names, KV layout).

## Tests

```bash
cd amba && python -m pytest -q          # 23 tests: pipeline logic, SDK adapter (fake binding), config, severity, real-model parity
```

`test_parity.py` needs the SmolVLM files; it checks prompt ids and pixels against the Hugging Face processor and the emulated pipeline's answer against the reference VLM.

## Honest limits

* The SDK Python binding was not available: its names are configuration, defaulting to the C++ API. Anything marked `VERIFY` must be checked on the board.
* The PC emulator proves the host logic, not the compiled flexibin (quantisation, operator support, NPU accuracy).
* `severity.latency` numbers are placeholders until measured on the board.
