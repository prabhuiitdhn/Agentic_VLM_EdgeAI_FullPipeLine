#!/usr/bin/env bash
# =====================================================================================================================
# onnx_to_flexibin.sh — convert the three SmolVLM-256M ONNX graphs into Ambarella flexibins with the CVflow ADK.
#
#   vision_encoder.onnx        ->  vision_encoder.flexibin
#   embed_tokens.onnx          ->  embed_tokens.flexibin
#   decoder_model_merged.onnx  ->  decoder_model_merged.flexibin      (the three files amba_vlm/ loads on the board)
#
# STATUS: written, NOT run and NOT tested (no SDK on the author's machine). Run it on the build server / ADK container where the SDK is
#         installed. Start with   DRY_RUN=1 ./onnx_to_flexibin.sh all   to see every command it would execute.
#
# WHAT IT DOES (the ADK flow: Makefile.in -> remoteconfig -> make cvb -> <network>_<UID>_bub_run_dir/flexibin)
#   check   preflight: tools, SDK paths, input files
#   freeze  give every graph static shapes (the ADK compiles fixed-shape graphs) and cast int64 / bool graph inputs to int32 / uint8
#   calib   build the DRA (quantisation-range) input binaries by running the ORIGINAL ONNX graphs on real images + prompts
#   config  write one Makefile.in per model (63 decoder inputs and 61 outputs are generated in a loop, not typed)
#   build   mkdir demo; remoteconfig <srcdir>; make cvb                      (compile to a DAG + flexibin)
#   sim     make ades_cvb                                                    (optional: bit-exact / fast simulation, no board needed)
#   prof-gen    (optional) make gen_prof: build the profiling run directory you copy to the board and run there
#   prof-report (optional) after copying the board's profiling output back into demo/out:  make layer_profiler  (per-layer cycles / DRAM)
#   collect copy the flexibins (+ any shapes json) to OUT_DIR under the names the board code expects
#   all     check, freeze, calib, config, build, collect                     (default)
#
# USAGE      ./onnx_to_flexibin.sh [all|check|freeze|calib|config|build|sim|prof-gen|prof-report|collect] [--only vision,embed,decoder] [--dry-run]
# REQUIRED   BUB_FWK_DIR   <sdk>/.../ambacv   (the CVflow framework dir of YOUR chip + OS; the ADK needs it for superdag_gen)
# DEFAULTS   ONNX_DIR = <repo>/models/vlm/SmolVLM-256M-Instruct/onnx  (folder with the FP32 originals: vision_encoder.onnx embed_tokens.onnx
#            decoder_model_merged.onnx); TOKENIZER_JSON = ONNX_DIR/../tokenizer.json. Override either from the environment.
# OPTIONAL   everything in section 1 can be overridden from the environment.
#
# IMPORTANT NOTES / THINGS TO VERIFY ON YOUR SDK (marked VERIFY below)
#   1. Feed the FP32 ONNX, not the *_int8 / *_q4 / *_bnb4 files: those use ONNX Runtime-specific operators (MatMulNBits, ConvInteger, ...)
#      that the ADK parser cannot read. The ADK quantises by itself (DRA).
#   2. VERIFY: the SmolVLM vision encoder contains a data-dependent NonZero (it selects patches with pixel_attention_mask). If the parser
#      rejects it, patch the graph (remove the mask branch: the mask is all ones) and pass it with FIXED_ONNX_VISION=/path/to/patched.onnx.
#   3. VERIFY: the ADK input data format has no 64-bit integer, so int64 inputs become int32 (bool -> uint8). Set dtypes in
#      config/amba_vlm.yaml to match (token_id / mask / position: int32). Check the tensor dtypes in the generated flexibin shapes json.
#   4. VERIFY: the decoder has 63 inputs / 61 outputs (30 layers x key/value). If your ADK limits the number of IO tensors, pack the KV cache
#      into fewer tensors (see pack_kv_cache.py in VLM_Cplusplus/InterviewQuestions) and update amba_vlm/spec.py + the YAML to match.
#   5. VERIFY: layer names containing dots (past_key_values.0.key). If the parser needs plain identifiers, rename the graph inputs/outputs
#      in the freeze step and keep tensors.* indices in the YAML in sync.
#   6. present.* is the FULL cache [1,kv,max_past+1,head_dim] (geometry.present_is_full_cache: true).
#   7. DRA precision defaults to fp16 (safest). After the accuracy check try fx16 or fx8 on the decoder for speed (DRA_OPT_DECODER).
# =====================================================================================================================
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# =====================================================================================================================
# 1. SETTINGS (override from the environment)
# =====================================================================================================================
ADK_PATH="${ADK_PATH:-/opt/cvtools/adk}"            # ADK install dir (contains Makefile.internal_cfg.in)
BUB_FWK_DIR="${BUB_FWK_DIR:-}"                      # REQUIRED  e.g. <sdk>/<...>/ambacv  (differs per chip and per RTOS/Linux)
CVAPI_VER="${CVAPI_VER:-7}"                         # CVAPI version of the framework: 6 or 7
ONNX_DIR="${ONNX_DIR:-$SCRIPT_DIR/../../models/vlm/SmolVLM-256M-Instruct/onnx}"   # default: the project's own SmolVLM folder (FP32 originals are there)
VISION_ONNX="${VISION_ONNX:-$ONNX_DIR/vision_encoder.onnx}"
EMBED_ONNX="${EMBED_ONNX:-$ONNX_DIR/embed_tokens.onnx}"
DECODER_ONNX="${DECODER_ONNX:-$ONNX_DIR/decoder_model_merged.onnx}"
# Already-prepared fixed-shape graphs (skip the freeze step for that model):
FIXED_ONNX_VISION="${FIXED_ONNX_VISION:-}"; FIXED_ONNX_EMBED="${FIXED_ONNX_EMBED:-}"; FIXED_ONNX_DECODER="${FIXED_ONNX_DECODER:-}"

WORK="${WORK:-$SCRIPT_DIR/work}"                    # scratch: fixed onnx, calibration bins, one ADK project per model
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/flexibin_out}"      # final flexibins land here

# SmolVLM-256M-Instruct geometry (must match amba/config/amba_vlm.yaml -> geometry)
IMAGE_SIZE="${IMAGE_SIZE:-512}"; IMAGE_TOKENS="${IMAGE_TOKENS:-64}"; HIDDEN="${HIDDEN:-576}"; VOCAB="${VOCAB:-49280}"
LAYERS="${LAYERS:-30}"; KV_HEADS="${KV_HEADS:-3}"; HEAD_DIM="${HEAD_DIM:-64}"; MAX_PAST="${MAX_PAST:-256}"

# Calibration (DRA) data: real images + prompts, run through the original graphs with ONNX Runtime.
CALIB_IMAGES="${CALIB_IMAGES:-}"                    # folder of representative JPG/PNG images (4-16 is enough). Empty = bring your own bins:
CALIB_DIR_VISION="${CALIB_DIR_VISION:-}"            #   <dir>/<input_name>/000000.bin  (same layout the 'calib' step writes under $WORK/calib/<role>)
CALIB_DIR_EMBED="${CALIB_DIR_EMBED:-}"; CALIB_DIR_DECODER="${CALIB_DIR_DECODER:-}"
TOKENIZER_JSON="${TOKENIZER_JSON:-$ONNX_DIR/../tokenizer.json}"
NUM_CALIB_IMAGES="${NUM_CALIB_IMAGES:-4}"           # decoder bins are ~12 MB each (60 KV tensors): keep this small
DECODER_CAPTURES_PER_IMAGE="${DECODER_CAPTURES_PER_IMAGE:-6}"

# ADK options
DRA_MODE="${DRA_MODE:-2}"                           # 2 = dynamic range analysis v2, 3 = v3 (slower, more tuning)
DRA_OPT_VISION="${DRA_OPT_VISION:-act-force-fp16,coeff-force-fp16}"   # alternatives: act-force-fx16,coeff-force-fx16 | act-force-fx8,coeff-force-fx8
DRA_OPT_EMBED="${DRA_OPT_EMBED:-act-force-fp16,coeff-force-fp16}"
DRA_OPT_DECODER="${DRA_OPT_DECODER:-act-force-fp16,coeff-force-fp16}"
SUPERDAG_TYPE="${SUPERDAG_TYPE:-7}"                 # 7 = plain mode: FlexiDAG IO is a raw data buffer (what VLMAmbaFwk uses)
OUTPUT_FP32="${OUTPUT_FP32:-1}"                     # 1 = all outputs float32 (the host code reads float32 logits / features / present.*)
EVAL_MODE="${EVAL_MODE:-0}"                         # for 'sim': 0 = ADES bit-exact with hardware (slower), 1 = AmbaCnn inference (faster)
CAST_INT_INPUTS="${CAST_INT_INPUTS:-1}"             # 1 = int64 -> int32 and bool -> uint8 graph inputs (VERIFY note 3)
SIMPLIFY="${SIMPLIFY:-0}"                           # 1 = run onnxsim after freezing (needs: pip install onnxsim)
ADK_DEBUG="${ADK_DEBUG:-0}"                         # 1 = make cvb USR_DBG_FLAG=1
DRY_RUN="${DRY_RUN:-0}"                             # 1 = print what would run, change nothing

declare -A NET=( [vision]=vlm_vision_encoder [embed]=vlm_embed_tokens [decoder]=vlm_decoder_merged )   # <= 22 chars (ADK limit); = comp_name used by amba_vlm
declare -A FINAL=( [vision]=vision_encoder [embed]=embed_tokens [decoder]=decoder_model_merged )
declare -A DRA_OPT=( [vision]="$DRA_OPT_VISION" [embed]="$DRA_OPT_EMBED" [decoder]="$DRA_OPT_DECODER" )

# =====================================================================================================================
# 2. HELPERS
# =====================================================================================================================
log()  { printf '\033[1;34m[onnx2flexibin]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }
run()  { printf '+ %s\n' "$*"; if [[ "$DRY_RUN" != "1" ]]; then "$@"; fi; }
need_cmd() { command -v "$1" >/dev/null 2>&1 || die "missing command '$1' ($2)"; }

src_onnx()   { case "$1" in vision) echo "$VISION_ONNX";; embed) echo "$EMBED_ONNX";; decoder) echo "$DECODER_ONNX";; esac; }
fixed_override() { case "$1" in vision) echo "$FIXED_ONNX_VISION";; embed) echo "$FIXED_ONNX_EMBED";; decoder) echo "$FIXED_ONNX_DECODER";; esac; }
fixed_onnx() { local o; o="$(fixed_override "$1")"; if [[ -n "$o" ]]; then echo "$o"; else echo "$WORK/fixed/${NET[$1]}_fixed.onnx"; fi; }
calib_dir()  { local v; case "$1" in vision) v="$CALIB_DIR_VISION";; embed) v="$CALIB_DIR_EMBED";; decoder) v="$CALIB_DIR_DECODER";; esac
               if [[ -n "$v" ]]; then echo "$v"; else echo "$WORK/calib/$1"; fi; }

ROLES=(vision embed decoder)
# ----- python helpers (heredocs: kept in this single file on purpose) -------------------------------------------------
py_freeze() {  # role src dst  -> static shapes + optional int64/bool input casts
  python3 - "$@" <<'PY'
import sys, onnx
from onnx import helper, TensorProto, shape_inference
from onnx.tools.update_model_dims import update_inputs_outputs_dims
role, src, dst, H, V, L, KV, HD, P, S, T, cast, simplify = sys.argv[1:14]
H, V, L, KV, HD, P, S, T = map(int, (H, V, L, KV, HD, P, S, T))
m = onnx.load(src)
if role == "vision":
    ins, outs = {"pixel_values": [1, 1, 3, S, S], "pixel_attention_mask": [1, 1, S, S]}, {"image_features": [1, T, H]}
elif role == "embed":
    ins, outs = {"input_ids": [1, 1]}, {"inputs_embeds": [1, 1, H]}
else:
    ins = {"inputs_embeds": [1, 1, H], "attention_mask": [1, P + 1], "position_ids": [1, 1]}
    outs = {"logits": [1, 1, V]}
    for l in range(L):
        for k in ("key", "value"):
            ins[f"past_key_values.{l}.{k}"] = [1, KV, P, HD]
            outs[f"present.{l}.{k}"] = [1, KV, P + 1, HD]
m = update_inputs_outputs_dims(m, ins, outs)
del m.graph.value_info[:]                      # stale symbolic shapes of intermediate tensors
m = shape_inference.infer_shapes(m)

def rename(graph, old, new):                   # rewire every consumer of `old` (also inside sub-graphs)
    for n in graph.node:
        for i, x in enumerate(n.input):
            if x == old:
                n.input[i] = new
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                rename(a.g, old, new)
            elif a.type == onnx.AttributeProto.GRAPHS:
                for g in a.graphs:
                    rename(g, old, new)

if cast == "1":                                # the ADK input data format has no int64 / bool: expose int32 / uint8 and cast back inside
    casts = []
    for vi in m.graph.input:
        t = vi.type.tensor_type
        if t.elem_type in (TensorProto.INT64, TensorProto.BOOL):
            orig = t.elem_type
            t.elem_type = TensorProto.INT32 if orig == TensorProto.INT64 else TensorProto.UINT8
            inner = vi.name + "__orig"
            rename(m.graph, vi.name, inner)
            casts.append(helper.make_node("Cast", [vi.name], [inner], to=orig, name="cast_in_" + vi.name.replace(".", "_")))
    nodes = casts + list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(nodes)

if simplify == "1":
    try:
        import onnxsim
        m, ok = onnxsim.simplify(m)
        print("onnxsim:", "ok" if ok else "check failed, kept the simplified graph anyway")
    except Exception as exc:                   # noqa: BLE001
        print("onnxsim skipped:", exc)
onnx.checker.check_model(m)
onnx.save(m, dst)
print(f"{role}: {len(m.graph.input)} inputs, {len(m.graph.output)} outputs -> {dst}")
PY
}

py_describe() {  # fixed.onnx -> lines  IN|name|df|P,D,H,W   OUT|name
  python3 - "$1" <<'PY'
import sys, onnx
from onnx import TensorProto as T
DF = {T.FLOAT: "1,2,0,7", T.FLOAT16: "1,1,0,4", T.INT32: "1,2,0,0", T.UINT8: "0,0,0,0", T.INT8: "1,0,0,0"}
m = onnx.load(sys.argv[1])
inits = {i.name for i in m.graph.initializer}
for vi in m.graph.input:
    if vi.name in inits:
        continue
    tt = vi.type.tensor_type
    if tt.elem_type not in DF:
        sys.exit(f"input {vi.name}: element type {tt.elem_type} has no ADK data format (use CAST_INT_INPUTS=1)")
    d = [x.dim_value for x in tt.shape.dim]
    if any(x <= 0 for x in d):
        sys.exit(f"input {vi.name}: shape {d} is not static (run the freeze step)")
    while len(d) > 4 and d[0] == 1:
        d.pop(0)
    if len(d) > 4:
        sys.exit(f"input {vi.name}: {len(d)}-D shape {d} does not fit the ADK P,D,H,W dimension")
    d = [1] * (4 - len(d)) + d
    print(f"IN|{vi.name}|{DF[tt.elem_type]}|{','.join(map(str, d))}")
for vo in m.graph.output:
    print(f"OUT|{vo.name}")
PY
}

py_calib() {  # builds DRA bins for all three models by running the ORIGINAL graphs
  python3 - "$@" <<'PY'
import os, sys, glob
import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer
(onnx_dir, tok_path, img_dir, out, n_img, caps, S, T, H, L, KV, HD, P) = sys.argv[1:14]
n_img, caps, S, T, H, L, KV, HD, P = map(int, (n_img, caps, S, T, H, L, KV, HD, P))
sess = lambda stem: ort.InferenceSession(os.path.join(onnx_dir, stem + ".onnx"), providers=["CPUExecutionProvider"])
vis, emb, dec = sess("vision_encoder"), sess("embed_tokens"), sess("decoder_model_merged")
tok = Tokenizer.from_file(tok_path)
IMG = tok.token_to_id("<image>")
files = sorted(f for ext in ("jpg", "jpeg", "png", "bmp") for f in glob.glob(os.path.join(img_dir, "*." + ext)))[:n_img]
if not files:
    sys.exit(f"no images in {img_dir}")
counter = {}
def save(role, name, arr):
    d = os.path.join(out, role, name)
    os.makedirs(d, exist_ok=True)
    k = counter.get((role, name), 0)
    np.ascontiguousarray(arr).tofile(os.path.join(d, f"{k:06d}.bin"))
    counter[(role, name)] = k + 1
questions = ["What color is the object?", "Describe the image in one sentence.", "Where is the object located?"]
seen_ids = set()
for n, f in enumerate(files):
    img = Image.open(f).convert("RGB").resize((S, S), Image.LANCZOS)
    px = ((np.asarray(img, np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None, None].astype(np.float32)
    ones = np.ones((1, 1, S, S), bool)
    feats = vis.run(None, {"pixel_values": px, "pixel_attention_mask": ones})[0].reshape(T, H)
    save("vision", "pixel_values", px)
    save("vision", "pixel_attention_mask", ones.astype(np.uint8))
    text = f"<|im_start|>User:<fake_token_around_image><global-img>{'<image>' * T}<fake_token_around_image>{questions[n % len(questions)]}<end_of_utterance>\nAssistant:"
    ids = tok.encode(text, add_special_tokens=False).ids
    seen_ids.update(i for i in ids if i != IMG)
    picks = set(np.linspace(0, len(ids) - 1, caps).astype(int).tolist())
    past = {f"past_key_values.{l}.{k}": np.zeros((1, KV, P, HD), np.float32) for l in range(L) for k in ("key", "value")}
    for i, tid in enumerate(ids):                          # the same static one-token-per-run window the board uses
        e = feats[ids[:i].count(IMG)] if tid == IMG else emb.run(None, {"input_ids": np.array([[tid]], np.int64)})[0].reshape(H)
        mask = np.zeros((1, P + 1), np.int64)
        mask[0, P - min(i, P):] = 1
        feeds = {"inputs_embeds": e.reshape(1, 1, H).astype(np.float32), "attention_mask": mask, "position_ids": np.array([[i]], np.int64), **past}
        if i in picks:                                     # capture exactly what the flexibin will receive (int32 masks / positions)
            save("decoder", "inputs_embeds", feeds["inputs_embeds"])
            save("decoder", "attention_mask", mask.astype(np.int32))
            save("decoder", "position_ids", feeds["position_ids"].astype(np.int32))
            for name, arr in past.items():
                save("decoder", name, arr)
        outs = dec.run(None, feeds)
        for l in range(L):
            for j, k in enumerate(("key", "value")):
                past[f"past_key_values.{l}.{k}"] = outs[1 + 2 * l + j][:, :, 1:, :].astype(np.float32)
    print(f"image {n + 1}/{len(files)} {os.path.basename(f)}: prompt {len(ids)} tokens")
ids_sorted = sorted(seen_ids)
for tid in ids_sorted[::max(1, len(ids_sorted) // 128)][:128]:   # an even spread over the vocabulary actually used, not just the smallest ids
    save("embed", "input_ids", np.array([[tid]], np.int32))
print("calibration bins written to", out)
PY
}

# ----- Makefile.in writer ---------------------------------------------------------------------------------------------
declare -A _first
mk_set() {  # file VAR value...   (first assignment '=', the following '+=' as the ADK expects for multiple layers)
  local f="$1" v="$2"; shift 2
  if [[ -z "${_first[$f:$v]:-}" ]]; then printf '%-30s = %s\n' "$v" "$*" >>"$f"; _first[$f:$v]=1
  else printf '%-30s += %s\n' "$v" "$*" >>"$f"; fi
}

# =====================================================================================================================
# 3. STEPS
# =====================================================================================================================
step_check() {
  log "preflight"
  need_cmd python3 "needed for the freeze / calibration helpers"
  python3 -c 'import onnx' 2>/dev/null || die "python module 'onnx' missing (pip install onnx)"
  [[ -n "$ONNX_DIR" || -n "$FIXED_ONNX_VISION$FIXED_ONNX_EMBED$FIXED_ONNX_DECODER" ]] || die "set ONNX_DIR (folder with the FP32 .onnx files)"
  for r in "${SELECTED[@]}"; do
    [[ -n "$(fixed_override "$r")" || -f "$(src_onnx "$r")" ]] || die "ONNX file not found for '$r': $(src_onnx "$r")"
  done
  if [[ "$DRY_RUN" != "1" ]]; then
    need_cmd make "ADK build"; need_cmd remoteconfig "ADK command that creates the working dir (run inside the ADK container / environment)"
    [[ -f "$ADK_PATH/Makefile.internal_cfg.in" ]] || die "ADK_PATH='$ADK_PATH' has no Makefile.internal_cfg.in (wrong ADK_PATH)"
    [[ -n "$BUB_FWK_DIR" && -d "$BUB_FWK_DIR" ]] || die "set BUB_FWK_DIR to the CVflow framework dir (<sdk>/.../ambacv)"
  else
    warn "dry run: tool / SDK checks skipped"
  fi
  if [[ -z "$CALIB_IMAGES" ]]; then
    for r in "${SELECTED[@]}"; do [[ -d "$(calib_dir "$r")" ]] || warn "no CALIB_IMAGES and no CALIB_DIR_${r^^}: the 'config' step will fail without DRA bins for '$r'"; done
  fi
  log "preflight OK"
}

step_freeze() {
  for r in "${SELECTED[@]}"; do
    if [[ -n "$(fixed_override "$r")" ]]; then log "freeze[$r]: using your prepared graph $(fixed_override "$r")"; continue; fi
    run mkdir -p "$WORK/fixed"
    log "freeze[$r]: static shapes + input casts -> $(fixed_onnx "$r")"
    if [[ "$DRY_RUN" == "1" ]]; then echo "+ py_freeze $r $(src_onnx "$r") $(fixed_onnx "$r") ..."; continue; fi
    py_freeze "$r" "$(src_onnx "$r")" "$(fixed_onnx "$r")" "$HIDDEN" "$VOCAB" "$LAYERS" "$KV_HEADS" "$HEAD_DIM" "$MAX_PAST" "$IMAGE_SIZE" "$IMAGE_TOKENS" "$CAST_INT_INPUTS" "$SIMPLIFY"
  done
}

step_calib() {
  if [[ -z "$CALIB_IMAGES" ]]; then log "calib: CALIB_IMAGES not set -> expecting your own bins in CALIB_DIR_* (skipped)"; return; fi
  [[ -f "$TOKENIZER_JSON" || "$DRY_RUN" == "1" ]] || die "tokenizer.json not found: $TOKENIZER_JSON (set TOKENIZER_JSON)"
  log "calib: running the ORIGINAL graphs on $NUM_CALIB_IMAGES image(s) from $CALIB_IMAGES"
  [[ "$CAST_INT_INPUTS" == "1" ]] || warn "calib writes int32 masks / positions / ids: it assumes CAST_INT_INPUTS=1"
  run mkdir -p "$WORK/calib"
  if [[ "$DRY_RUN" == "1" ]]; then echo "+ py_calib $ONNX_DIR $TOKENIZER_JSON $CALIB_IMAGES $WORK/calib ..."; return; fi
  python3 -c 'import onnxruntime, PIL, tokenizers' 2>/dev/null || die "calibration needs: pip install onnxruntime pillow tokenizers numpy"
  py_calib "$ONNX_DIR" "$TOKENIZER_JSON" "$CALIB_IMAGES" "$WORK/calib" "$NUM_CALIB_IMAGES" "$DECODER_CAPTURES_PER_IMAGE" \
           "$IMAGE_SIZE" "$IMAGE_TOKENS" "$HIDDEN" "$LAYERS" "$KV_HEADS" "$HEAD_DIM" "$MAX_PAST"
}

step_config() {
  for r in "${SELECTED[@]}"; do
    local net="${NET[$r]}" proj="$WORK/$r/proj" mf="$WORK/$r/proj/Makefile.in" cdir; cdir="$(calib_dir "$r")"
    log "config[$r]: $mf"
    if [[ "$DRY_RUN" == "1" ]]; then echo "+ write $mf (inputs/outputs read from $(fixed_onnx "$r"))"; continue; fi
    [[ -f "$(fixed_onnx "$r")" ]] || die "fixed graph missing: $(fixed_onnx "$r") (run the freeze step)"
    [[ -d "$cdir" ]] || die "no calibration data for '$r': $cdir (set CALIB_IMAGES or CALIB_DIR_${r^^})"
    mkdir -p "$proj"; : >"$mf"
    cat >"$mf" <<EOF
################################################################################
# Generated by onnx_to_flexibin.sh for '$r'. Edit the script settings, not this file.
# The ADK reads this as its Makefile.in (see the comments of your ADK's own template).
################################################################################
EOF
    mk_set "$mf" USR_ADK_PATH "$ADK_PATH"
    mk_set "$mf" USR_NETWORK "$net"
    mk_set "$mf" USR_PARSER_ENV onnx
    mk_set "$mf" USR_ONNX_FILE "$(realpath "$(fixed_onnx "$r")")"
    mk_set "$mf" USR_DRA_MODE "$DRA_MODE"
    mk_set "$mf" USR_DRA_OPT "${DRA_OPT[$r]}"
    local kind name df dim
    while IFS='|' read -r kind name df dim; do
      if [[ "$kind" == "IN" ]]; then
        [[ -d "$cdir/$name" ]] || die "calibration folder missing for input '$name': $cdir/$name"
        mk_set "$mf" USR_TEST_INPUT_DRA_DIR "$(realpath "$cdir/$name")"
        mk_set "$mf" USR_TEST_INPUT_LAYER "$name"
        mk_set "$mf" USR_TEST_INPUT_DIR "$(realpath "$cdir/$name")"     # file-in/file-out test reuses the calibration bins
        mk_set "$mf" USR_TEST_INPUT_DF "$df"
        mk_set "$mf" USR_TEST_INPUT_CF 2                                  # 2 = binary format (no colour conversion)
        mk_set "$mf" USR_TEST_INPUT_DIM "$dim"
      else
        mk_set "$mf" USR_TEST_OUT_LAYER "$name"
      fi
    done < <(py_describe "$(fixed_onnx "$r")")
    grep -q '^USR_TEST_OUT_LAYER' "$mf" || die "no inputs/outputs were read from $(fixed_onnx "$r") (see the python error above)"
    if [[ "$OUTPUT_FP32" == "1" ]]; then mk_set "$mf" USR_OUTPUT_FP32_FLAG 1; fi
    mk_set "$mf" USR_BUB_FWK_DIR "$BUB_FWK_DIR"
    mk_set "$mf" USR_BUB_FWK_CVAPI_VER "$CVAPI_VER"
    mk_set "$mf" USR_SUPERDAG_TYPE "$SUPERDAG_TYPE"
    mk_set "$mf" USR_CVB_EVAL_MODE "$EVAL_MODE"
    printf '\ninclude Makefile.internal_cfg\n' >>"$mf"
  done
}

step_build() {  # ADK: mkdir demo; cd demo; remoteconfig <srcdir>; make cvb
  for r in "${SELECTED[@]}"; do
    local proj="$WORK/$r/proj" demo="$WORK/$r/demo"
    log "build[$r]: remoteconfig + make cvb   (this is the long step: DRA + compile)"
    run mkdir -p "$demo"
    if [[ "$DRY_RUN" == "1" ]]; then echo "+ (cd $demo && remoteconfig $proj && make cvb)"; continue; fi
    ( cd "$demo" && remoteconfig "$proj" && make cvb $([[ "$ADK_DEBUG" == "1" ]] && echo USR_DBG_FLAG=1) ) \
      || die "make cvb failed for '$r'. Send the error log (demo/out/log) and the demo directory to Ambarella support, as the ADK guide asks."
  done
}

step_sim() {  # optional: run the DAG in the ADK simulator (no board)
  for r in "${SELECTED[@]}"; do
    log "sim[$r]: make ades_cvb  (USR_CVB_EVAL_MODE=$EVAL_MODE; 0 = bit-exact with hardware, 1 = faster)"
    run bash -c "cd '$WORK/$r/demo' && make ades_cvb"
  done
}

step_prof_gen() {  # optional: build the profiling run directory; copy it to the board, run it, copy the output back, then prof-report
  for r in "${SELECTED[@]}"; do
    log "prof-gen[$r]: make gen_prof  -> demo/out/<network>_*_bub_prof_run_dir  (copy to the board and run its run.sh)"
    run bash -c "cd '$WORK/$r/demo' && make gen_prof"
  done
}

step_prof_report() {  # after the board's profiling output (bub_prof_out) was copied back into demo/out
  for r in "${SELECTED[@]}"; do
    log "prof-report[$r]: make layer_profiler  (writes the profiler spreadsheet: per-layer cycles, DRAM traffic)"
    run bash -c "cd '$WORK/$r/demo' && make layer_profiler"
  done
}

step_collect() {
  run mkdir -p "$OUT_DIR"
  for r in "${SELECTED[@]}"; do
    local net="${NET[$r]}" demo="$WORK/$r/demo" rundir
    if [[ "$DRY_RUN" == "1" ]]; then echo "+ copy $demo/out/${net}_*_bub_run_dir -> $OUT_DIR/${FINAL[$r]}.flexibin"; continue; fi
    rundir="$(ls -dt "$demo"/out/"${net}"_*_bub_run_dir 2>/dev/null | head -n1 || true)"
    [[ -n "$rundir" ]] || die "no out/${net}_<UID>_bub_run_dir under $demo (did 'make cvb' finish?)"
    cp -r "$rundir" "$OUT_DIR/${FINAL[$r]}_bub_run_dir"
    local fb; fb="$(find "$rundir" -maxdepth 3 \( -iname '*.flexibin' -o \( -iname 'flexibin' -type f \) \) | head -n1 || true)"
    if [[ -n "$fb" ]]; then
      cp "$fb" "$OUT_DIR/${FINAL[$r]}.flexibin"; log "collect[$r]: $OUT_DIR/${FINAL[$r]}.flexibin"
    else
      warn "collect[$r]: no *.flexibin file found; the whole run dir was copied to $OUT_DIR/${FINAL[$r]}_bub_run_dir (inspect: ls -R)"
    fi
    mkdir -p "$OUT_DIR/${FINAL[$r]}_meta"; find "$rundir" -maxdepth 3 -iname '*.json' -exec cp {} "$OUT_DIR/${FINAL[$r]}_meta/" \; 2>/dev/null || true
  done
  cat <<EOF

NEXT (on the board; paths match amba/config/amba_vlm.yaml):
  1. copy to the SD card / board:  $OUT_DIR/{vision_encoder,embed_tokens,decoder_model_merged}.flexibin  +  tokenizer.json   ->  /mnt/sd/vlm/
  2. check tensor order / dtypes in the *_meta/*.json files against amba/config/amba_vlm.yaml (tensors.*, dtypes.*, geometry.*)
  3. python -m amba_vlm doctor && python -m amba_vlm run --image test.jpg --question "What color is the object?"
EOF
}

# =====================================================================================================================
# 4. MAIN
# =====================================================================================================================
usage() { sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
CMD="all"; ONLY="vision,embed,decoder"
while [[ $# -gt 0 ]]; do
  case "$1" in
    all|check|freeze|calib|config|build|sim|prof-gen|prof-report|collect) CMD="$1";;
    --only) ONLY="${2:?--only needs a list}"; shift;;
    --dry-run) DRY_RUN=1;;
    -h|--help) usage; exit 0;;
    *) die "unknown argument '$1' (use --help)";;
  esac
  shift
done
IFS=',' read -r -a SELECTED <<<"$ONLY"
for r in "${SELECTED[@]}"; do [[ -n "${NET[$r]:-}" ]] || die "--only: unknown model '$r' (vision, embed, decoder)"; done

case "$CMD" in
  all)     step_check; step_freeze; step_calib; step_config; step_build; step_collect;;
  check)   step_check;;
  freeze)  step_freeze;;
  calib)   step_calib;;
  config)  step_config;;
  build)   step_build;;
  sim)     step_sim;;
  prof-gen)    step_prof_gen;;
  prof-report) step_prof_report;;
  collect) step_collect;;
esac
log "done: $CMD"
