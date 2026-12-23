"""Test doubles: a deterministic fake tokenizer and fake flexibin backends that obey the real buffer interface."""
from __future__ import annotations

import re
import zlib

import numpy as np

from amba_vlm.config import AmbaConfig
from amba_vlm.flexi import FlexiBackend
from amba_vlm.spec import build_specs

SPECIALS = {"<image>": 5, "<end_of_utterance>": 6, "<fake_token_around_image>": 7, "<global-img>": 8, "<|im_start|>": 9}


class FakeTokenizer:
    def token_to_id(self, token):
        return SPECIALS.get(token)

    def encode(self, text):
        out = []
        for part in re.split("(" + "|".join(map(re.escape, SPECIALS)) + ")", text):
            if part in SPECIALS:
                out.append(SPECIALS[part])
            else:
                out += [100 + zlib.crc32(w.encode()) % 900 for w in part.replace("\n", " ").split()]
        return out

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


class Recorder:
    """Shared log of what the fake decoder received on every run."""

    def __init__(self):
        self.steps = []   # dicts: embed0, position, visible (mask sum), past_visible


class FakeFlexi(FlexiBackend):
    """vision: feature row r is filled with 1000+r · embed: vector filled with the token id · decoder: next token = marker + 1.
    present.* = [past ; new row filled with embed[0]] (full cache) or only the new row."""
    name = "fake"

    def __init__(self, role, cfg: AmbaConfig, rec: Recorder, fail_decoder_at=None):
        self.role, self.cfg, self.rec, self.fail_at = role, cfg, rec, fail_decoder_at
        self.spec = build_specs(cfg)[role]
        self.inp = {i: np.zeros(s.shape, s.dtype) for i, s in self.spec.inputs.items()}
        self.out = {i: np.zeros(s.shape, s.dtype) for i, s in self.spec.outputs.items()}
        self.calls = 0

    def init(self, path, name):
        return 0

    def input_buffer(self, index, dtype, shape):
        return self.inp[index]

    def output_buffer(self, index, dtype, shape):
        return self.out[index]

    def run(self):
        g, t = self.cfg.geometry, self.cfg.tensors
        self.calls += 1
        if self.role == "vision":
            feats = self.out[t.vis_out_features].reshape(g.image_tokens, g.hidden)
            feats[:] = (1000 + np.arange(g.image_tokens))[:, None]
        elif self.role == "embed":
            self.out[t.emb_out_embeds][...] = float(self.inp[t.emb_in_ids].reshape(-1)[0])
        else:
            if self.fail_at is not None and self.calls == self.fail_at:
                return 77
            marker = float(self.inp[t.dec_in_embeds].reshape(-1)[0])
            mask = self.inp[t.dec_in_mask]
            right = g.kv_layout == "right_padded"
            d = np.diff(mask[0])
            self.rec.steps.append({"embed0": marker, "position": int(self.inp[t.dec_in_pos].reshape(-1)[0]),
                                   "visible": int(mask.sum()), "mask_ok": bool(np.all(d <= 0) if right else np.all(d >= 0))})
            logits = self.out[t.dec_out_logits].reshape(-1)
            logits[:] = 0
            logits[int(marker) + 1] = 1.0
            for i in range(2 * g.layers):
                past = self.inp[t.dec_in_past_base + i]
                pres = self.out[t.dec_out_present_base + i]
                if g.present_is_full_cache:
                    pres[...] = 0
                    pres[:, :, :-1, :] = past
                    # the real ONNX graph writes the new key at index sum(mask)-1 (right-padded); the C++ convention appends at the end
                    pres[:, :, (int(mask.sum()) - 1) if right else -1, :] = marker
                else:
                    pres[...] = marker
        return 0


def make_factory(cfg, rec, **kw):
    return lambda role: FakeFlexi(role, cfg, rec, **kw if role == "decoder" else {})
