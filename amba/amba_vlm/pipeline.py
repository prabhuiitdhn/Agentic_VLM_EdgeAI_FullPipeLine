"""VLMAmbaFwk — SmolVLM-256M on an Amba CV board from three pre-built flexibins. Python port of vlm_amba_wrapper.cpp.

INPUTS (produced offline; paths come from the YAML / set_paths() / VLM_FLEXIBIN_* env vars)
    vision_encoder.flexibin  <- onnx/vision_encoder.onnx        embed_tokens.flexibin <- onnx/embed_tokens.onnx
    decoder_model_merged.flexibin <- onnx/decoder_model_merged.onnx        tokenizer.json (host tokenizer, CPU)

WORKFLOW (identical to the C++ code)
 A) vlm_amba_init()  once:  resolve paths (env > set_paths > config) -> init the 3 flexibins (batch 1, alloc_input) -> tokenizer + 2 special ids
 B) vlm_amba_main(image, question)  per request:
      1 RunVision   RGB -> 512x512 CHW float (CPU) -> vision input buffer (+ all-ones mask) -> run -> image_features [64 x 576]
      2 prompt      text with 64 <image> placeholders -> tokenizer ids (CPU)
      3 ResetKv     zero the 60 past_key_values input buffers (the fixed KV window)
      4 Prefill     for every prompt token i: <image> -> next feature row, else embed flexibin -> decoder step (position i, i tokens of past)
      5 Decode      greedy argmax; embed(next) -> decoder step -> argmax, until <end_of_utterance> or max_new_tokens
      6 detokenise  ids -> text (CPU)
The decoder is a STATIC graph: ONE token per run and a fixed window of max_past KV slots, so the prompt costs ~81+ decoder runs, not one
batched pass: that is why latency is dominated by prefill on this design. kv_layout says where valid tokens sit in the window:
right_padded (MEASURED behaviour of the ONNX graphs in models/: new key written at index sum(mask)-1) or left_padded (the C++ reference's
sliding window; only correct if the flexibin graph was rewritten to that convention). See docs/KV_LAYOUT_FINDING.md.

Return codes: 0 ok · 1 init/tokenizer · 2 prompt too long · 3 too many <image> tokens · 4 no logits · 5 position out of range for an int8 dtype
(other values are SDK error codes).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import numpy as np

from amba_vlm.config import AmbaConfig
from amba_vlm.flexi import BackendFactory, FlexiBackend
from amba_vlm.host import HostTokenizer, TokenizerLike, preprocess, prompt_ids
from amba_vlm.sdk import make_backend_factory
from amba_vlm.spec import COMP_NAMES, ROLES, build_specs

log = logging.getLogger("amba_vlm")

OK, ERR_INIT, ERR_PROMPT_TOO_LONG, ERR_TOO_MANY_IMAGE_TOKENS, ERR_NO_LOGITS, ERR_POSITION_RANGE = 0, 1, 2, 3, 4, 5


class VLMAmbaFwk:
    def __init__(self, cfg: AmbaConfig, backend_factory: Optional[BackendFactory] = None, tokenizer: Optional[TokenizerLike] = None) -> None:
        self.cfg = cfg
        self.backend_name = "injected"
        if backend_factory is None:
            backend_factory, self.backend_name = make_backend_factory(cfg)
        self._factory = backend_factory
        self._specs = build_specs(cfg)
        self._paths = {"vision": cfg.paths.vision_flexibin, "embed": cfg.paths.embed_flexibin,
                       "decoder": cfg.paths.decoder_flexibin, "tokenizer": cfg.paths.tokenizer_json}
        self._paths = {k: cfg.resolve(v) for k, v in self._paths.items()}
        self._obj: dict[str, FlexiBackend] = {}
        self._tok: Optional[TokenizerLike] = tokenizer
        self._tok_ready = False
        self._image_id = -1
        self._stop_id = -1
        g = cfg.geometry
        self._features = np.zeros((g.image_tokens, g.hidden), np.float32)
        self._text = ""
        self._out_ids: list[int] = []
        self.stats: dict[str, float] = {}

    # ---- public API (C++ names kept as aliases) -------------------------------------------------------------
    def set_paths(self, vision: str = "", embed: str = "", decoder: str = "", tokenizer_json: str = "") -> None:
        """Optional: override the default flexibin / tokenizer paths before vlm_amba_init(). Empty string keeps the current value."""
        for key, val in (("vision", vision), ("embed", embed), ("decoder", decoder), ("tokenizer", tokenizer_json)):
            if val:
                self._paths[key] = val

    def get_text(self) -> str:
        return self._text

    def get_token_ids(self) -> list[int]:
        return list(self._out_ids)

    # ---- A) init --------------------------------------------------------------------------------------------
    def vlm_amba_init(self) -> int:
        env = {"vision": "VLM_FLEXIBIN_VISION", "embed": "VLM_FLEXIBIN_EMBED", "decoder": "VLM_FLEXIBIN_DECODER", "tokenizer": "VLM_TOKENIZER_JSON"}
        for key, var in env.items():  # A1: env vars win over set_paths() and the config
            if os.environ.get(var):
                self._paths[key] = os.environ[var]
        rc = OK
        for role in ROLES:  # A2: vision -> embed -> decoder; stop at the first failure
            rc = self._init_one(role)
            if rc != OK:
                log.error("init of the %s flexibin failed with code %s", role, rc)
                return rc
        try:  # A3: tokenizer (CPU) and the two special ids
            if self._tok is None:
                self._tok = HostTokenizer(self._paths["tokenizer"])
            self._image_id = self._tok.token_to_id(self.cfg.prompt.image_token)
            self._stop_id = self._tok.token_to_id(self.cfg.prompt.stop_token)
        except Exception as exc:  # noqa: BLE001 - missing file / package: report as the local init error
            log.error("tokenizer load failed: %s", exc)
            return ERR_INIT
        self._tok_ready = True
        if self._image_id is None or self._stop_id is None or self._image_id < 0 or self._stop_id < 0:
            return ERR_INIT
        return OK

    def _init_one(self, role: str) -> int:
        be = self._factory(role)
        rc = be.init(self._paths[role], COMP_NAMES[role])
        if rc == OK:
            self._obj[role] = be
        return rc

    # ---- B) one image + question ----------------------------------------------------------------------------
    def vlm_amba_main(self, image_rgb: np.ndarray, question: str, max_new_tokens: Optional[int] = None) -> int:
        t0 = time.perf_counter()
        g, cfg = self.cfg.geometry, self.cfg
        self._text, self._out_ids, self.stats = "", [], {}
        if not self._tok_ready or self._tok is None:
            return ERR_INIT
        max_new = cfg.generation.max_new_tokens if max_new_tokens is None else max_new_tokens

        rc = self._run_vision(image_rgb)  # B1
        self.stats["vision_ms"] = (time.perf_counter() - t0) * 1000
        if rc != OK:
            return rc

        ids = prompt_ids(self._tok, cfg, question)  # B2
        if len(ids) >= g.max_past:
            return ERR_PROMPT_TOO_LONG
        max_new = min(max_new, g.max_past - len(ids) + 1)

        self._reset_kv()  # B3
        t1 = time.perf_counter()
        logits: Optional[np.ndarray] = None
        img_idx = 0
        embed = np.zeros(g.hidden, np.float32)
        for i, tid in enumerate(ids):  # B4: prefill, one token per decoder run
            if tid == self._image_id:
                if img_idx >= g.image_tokens:
                    return ERR_TOO_MANY_IMAGE_TOKENS
                embed[:] = self._features[img_idx]
                img_idx += 1
            else:
                rc = self._embed_token(tid, embed)
                if rc != OK:
                    return rc
            rc, logits = self._decoder_step(embed, i, i)
            if rc != OK:
                return rc
        self.stats["prefill_ms"] = (time.perf_counter() - t1) * 1000
        self.stats["prompt_tokens"] = len(ids)
        if logits is None:
            return ERR_NO_LOGITS

        t2 = time.perf_counter()  # B5: greedy decode; the last generated token is never fed back
        past_len = len(ids)
        nxt = int(np.argmax(logits))
        self._out_ids.append(nxt)
        rc = OK
        while len(self._out_ids) < max_new and nxt != self._stop_id:
            rc = self._embed_token(nxt, embed)
            if rc == OK:
                rc, logits = self._decoder_step(embed, past_len, past_len)
            if rc != OK or logits is None:
                break
            past_len += 1
            nxt = int(np.argmax(logits))
            self._out_ids.append(nxt)
        self.stats["decode_ms"] = (time.perf_counter() - t2) * 1000
        self.stats["new_tokens"] = len(self._out_ids)
        self._text = self._tok.decode(self._out_ids)  # B6
        self.stats["total_ms"] = (time.perf_counter() - t0) * 1000
        return rc

    # ---- steps ----------------------------------------------------------------------------------------------
    def _spec_in(self, role: str, idx: int):
        s = self._specs[role].inputs[idx]
        return self._obj[role].input_buffer(idx, s.dtype, s.shape)

    def _spec_out(self, role: str, idx: int):
        s = self._specs[role].outputs[idx]
        return self._obj[role].output_buffer(idx, s.dtype, s.shape)

    def _run_vision(self, image_rgb: np.ndarray) -> int:
        g, t = self.cfg.geometry, self.cfg.tensors
        px = preprocess(image_rgb, g.image_size, g.image_mean, g.image_std)  # CPU preprocessing
        self._spec_in("vision", t.vis_in_pixels)[...] = px.reshape(self._specs["vision"].inputs[t.vis_in_pixels].shape)
        self._spec_in("vision", t.vis_in_pixel_mask)[...] = 1                 # pixel_attention_mask: all ones (no padding)
        rc = self._obj["vision"].run()                                         # blocking
        if rc == OK:  # copy out: the output buffer is only valid until the next run
            self._features[...] = self._spec_out("vision", t.vis_out_features).reshape(g.image_tokens, g.hidden)
        return rc

    def _embed_token(self, tid: int, dst: np.ndarray) -> int:
        t = self.cfg.tensors
        self._spec_in("embed", t.emb_in_ids)[...] = tid
        rc = self._obj["embed"].run()
        if rc == OK:
            dst[:] = self._spec_out("embed", t.emb_out_embeds).reshape(-1)
        return rc

    def _reset_kv(self) -> None:
        """New sequence: the past_key_values inputs become all zeros (also fully masked out until real tokens are written)."""
        g, t = self.cfg.geometry, self.cfg.tensors
        for i in range(2 * g.layers):
            self._spec_in("decoder", t.dec_in_past_base + i)[...] = 0

    def _update_kv(self, past_len: int) -> None:
        """Move present.* back into past_key_values.* for the next step. `past_len` = tokens in the window BEFORE this step.
        right_padded: the graph already placed the new key at index past_len of the full cache -> keep the first max_past rows.
        left_padded : slide the window by one token: past <- present, newest token last (oldest slot dropped)."""
        g, t = self.cfg.geometry, self.cfg.tensors
        right = g.kv_layout == "right_padded"
        for i in range(2 * g.layers):
            past = self.inp_past(i)                                           # [1, kv, max_past, hd]
            pres = self._spec_out("decoder", t.dec_out_present_base + i)      # full: [1, kv, max_past+1, hd]; else [1, kv, 1, hd]
            if g.present_is_full_cache:
                np.copyto(past, pres[:, :, :g.max_past, :] if right else pres[:, :, 1:, :])
            elif right:
                past[:, :, past_len, :] = pres[:, :, 0, :]
            else:
                np.copyto(past[:, :, :-1, :], past[:, :, 1:, :].copy())       # copy(): source and destination overlap
                np.copyto(past[:, :, -1:, :], pres)

    def inp_past(self, i: int) -> np.ndarray:
        return self._spec_in("decoder", self.cfg.tensors.dec_in_past_base + i)

    def _decoder_step(self, embed: np.ndarray, position: int, past_len: int) -> tuple[int, Optional[np.ndarray]]:
        """One decoder run for ONE token. `position` is its absolute position, `past_len` the number of tokens already in the KV window."""
        g, t, dt = self.cfg.geometry, self.cfg.tensors, self.cfg.dtypes
        if dt.position == "int8" and position > 127:
            return ERR_POSITION_RANGE, None
        self._spec_in("decoder", t.dec_in_embeds)[...] = embed.reshape(1, 1, g.hidden)
        mask = self._spec_in("decoder", t.dec_in_mask)
        mask[...] = 0
        n_valid = min(past_len, g.max_past)
        if g.kv_layout == "right_padded":
            mask[0, : n_valid + 1] = 1                                         # valid past tokens first, then the current one
        else:
            mask[0, g.max_past - n_valid:] = 1                                 # left-padded: the last past_len past slots + the current token
        self._spec_in("decoder", t.dec_in_pos)[...] = position
        rc = self._obj["decoder"].run()                                        # past_key_values.* already hold the window from the last _update_kv()
        if rc != OK:
            return rc, None
        logits = self._spec_out("decoder", t.dec_out_logits).reshape(-1)       # valid until the next run: consumed before it
        out = np.array(logits, copy=True) if logits.size else None
        self._update_kv(past_len)                                              # feed present.* back as the next step's past_key_values.*
        return (OK, out) if out is not None else (ERR_NO_LOGITS, None)

    # ---- C++-style aliases ----------------------------------------------------------------------------------
    VLM_AmbaInit = vlm_amba_init
    VLM_Amba_Main = vlm_amba_main
    SetPaths = set_paths
    GetText = get_text
    GetTokenIds = get_token_ids
