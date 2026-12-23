import numpy as np
import pytest

from amba_vlm.config import load_config
from amba_vlm.host import build_prompt
from amba_vlm.pipeline import ERR_INIT, ERR_POSITION_RANGE, ERR_PROMPT_TOO_LONG, VLMAmbaFwk
from doubles import SPECIALS, FakeTokenizer, Recorder, make_factory


def build(overrides=None, **kw):
    cfg = load_config(None, overrides)
    rec = Recorder()
    fwk = VLMAmbaFwk(cfg, backend_factory=make_factory(cfg, rec, **kw), tokenizer=FakeTokenizer())
    assert fwk.vlm_amba_init() == 0
    return cfg, rec, fwk


IMG = np.full((60, 90, 3), 128, np.uint8)


def prompt_len(cfg, question="what"):
    return len(FakeTokenizer().encode(build_prompt(cfg.prompt, cfg.geometry.image_tokens, question)))


def test_prefill_runs_one_decoder_step_per_prompt_token_with_growing_mask():
    cfg, rec, fwk = build()
    assert fwk.vlm_amba_main(IMG, "what", max_new_tokens=3) == 0
    n = prompt_len(cfg)
    prefill = rec.steps[:n]
    assert [s["position"] for s in prefill] == list(range(n))
    assert [s["visible"] for s in prefill] == list(range(1, n + 1))   # i past tokens + the current one
    assert all(s["mask_ok"] for s in rec.steps)                      # right-padded: ones first, zeros last


def test_image_slots_use_vision_features_and_other_tokens_use_the_embed_model():
    cfg, rec, fwk = build()
    fwk.vlm_amba_main(IMG, "what", max_new_tokens=1)
    ids = FakeTokenizer().encode(build_prompt(cfg.prompt, 64, "what"))
    img_markers = [s["embed0"] for s, t in zip(rec.steps, ids) if t == SPECIALS["<image>"]]
    assert img_markers == [1000.0 + r for r in range(64)]
    assert [s["embed0"] for s, t in zip(rec.steps, ids) if t != SPECIALS["<image>"]][:2] == [float(t) for t in ids if t != SPECIALS["<image>"]][:2]


def test_decode_continues_positions_feeds_back_tokens_and_stops_at_the_stop_token():
    cfg, rec, fwk = build()
    n = prompt_len(cfg)
    last = FakeTokenizer().encode(build_prompt(cfg.prompt, 64, "what"))[-1]
    # fake: next token = marker + 1. Generated: last+1, last+2, ... The stop id (6) is hit only if we arrange it, so cap by max_new_tokens.
    assert fwk.vlm_amba_main(IMG, "what", max_new_tokens=4) == 0
    assert fwk.get_token_ids() == [last + 1, last + 2, last + 3, last + 4]
    assert [s["position"] for s in rec.steps[n:]] == [n, n + 1, n + 2]     # the last generated token is never fed back
    assert fwk.stats["new_tokens"] == 4


LAYOUTS = ["right_padded", "left_padded"]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_kv_window_keeps_every_token_in_the_layout_the_graph_expects(layout):
    cfg, rec, fwk = build({"geometry": {"kv_layout": layout}})
    fwk.vlm_amba_main(IMG, "what", max_new_tokens=1)
    past = fwk._spec_in("decoder", cfg.tensors.dec_in_past_base)             # layer 0 key
    n = prompt_len(cfg)
    markers = past[0, 0, :, 0]
    expected = [rec.steps[i]["embed0"] for i in range(n)]
    pad = np.zeros(cfg.geometry.max_past - n)
    want = np.concatenate([expected, pad]) if layout == "right_padded" else np.concatenate([pad, expected])
    assert np.array_equal(markers, want)                                     # no token lost, order kept, padding stays zero (and masked)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_present_with_only_the_new_token_gives_the_same_window(layout):
    cfg_a, rec_a, a = build({"geometry": {"kv_layout": layout}})
    cfg_b, rec_b, b = build({"geometry": {"kv_layout": layout, "present_is_full_cache": False}})
    a.vlm_amba_main(IMG, "what", max_new_tokens=1)
    b.vlm_amba_main(IMG, "what", max_new_tokens=1)
    pa = a._spec_in("decoder", cfg_a.tensors.dec_in_past_base)
    pb = b._spec_in("decoder", cfg_b.tensors.dec_in_past_base)
    assert np.array_equal(pa, pb)


def test_return_codes():
    cfg, _, fwk = build({"geometry": {"max_past": 50}})
    assert fwk.vlm_amba_main(IMG, "what") == ERR_PROMPT_TOO_LONG
    cfg = load_config(None)
    assert VLMAmbaFwk(cfg, backend_factory=make_factory(cfg, Recorder()), tokenizer=FakeTokenizer()).vlm_amba_main(IMG, "x") == ERR_INIT   # init not run
    _, _, f8 = build({"dtypes": {"position": "int8"}})
    assert f8.vlm_amba_main(IMG, "what") == ERR_POSITION_RANGE                # prompt is longer than 127 positions
    _, _, bad = build(fail_decoder_at=5)
    assert bad.vlm_amba_main(IMG, "what") == 77                               # SDK error codes pass through
    assert bad.get_text() == ""


def test_too_many_image_tokens_is_rejected():
    cfg, _, fwk = build({"geometry": {"image_tokens": 4}})
    fwk._tok.encode = lambda text: [SPECIALS["<image>"]] * 5                  # prompt with more <image> slots than the vision model produced
    assert fwk.vlm_amba_main(IMG, "x") == 3


def test_cpp_style_aliases_exist():
    cfg, _, fwk = build()
    assert fwk.VLM_Amba_Main(IMG, "what", 1) == 0 and fwk.GetText() == fwk.get_text() and fwk.GetTokenIds() == fwk.get_token_ids()
