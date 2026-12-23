import ctypes
import types

import numpy as np
import pytest
from pydantic import ValidationError

from amba_vlm.config import load_config
from amba_vlm.flexi import SdkUnavailableError
from amba_vlm.sdk import AmbaSdkBackend, as_array, make_backend_factory, prepare_sdk, resolve_run_mode
from amba_vlm.severity import LatencyModel, SeverityPlanner


# ------------------------------------------------------------------------------------------------ config
def test_env_wins_over_config_and_relative_paths_resolve_against_the_yaml_folder(tmp_path, monkeypatch):
    (tmp_path / "c.yaml").write_text("paths: {vision_flexibin: rel/v.flexibin, tokenizer_json: /abs/tok.json}\n", encoding="utf-8")
    cfg = load_config(tmp_path / "c.yaml")
    monkeypatch.delenv("VLM_FLEXIBIN_VISION", raising=False)
    monkeypatch.delenv("VLM_TOKENIZER_JSON", raising=False)
    p = cfg.resolve_env()
    assert p["vision"].replace("\\", "/").endswith("rel/v.flexibin") and str(tmp_path.name) in p["vision"] and p["tokenizer"] == "/abs/tok.json"
    monkeypatch.setenv("VLM_FLEXIBIN_VISION", "/env/v.flexibin")
    assert cfg.resolve_env()["vision"] == "/env/v.flexibin"


def test_sdk_root_placeholder_and_env_override(monkeypatch):
    cfg = load_config(None, {"sdk": {"root": "/from/yaml"}})
    monkeypatch.delenv("AMBA_SDK_ROOT", raising=False)
    assert cfg.expand("{root}/python") == "/from/yaml/python"
    monkeypatch.setenv("AMBA_SDK_ROOT", "/from/env")
    assert cfg.expand("{root}/python") == "/from/env/python"


def test_a_typo_in_the_config_fails_at_start_up():
    with pytest.raises(ValidationError):
        load_config(None, {"geometry": {"max_pasts": 1}})


# ------------------------------------------------------------------------------------------------ SDK adapter (fake binding)
def fake_module():
    class Cfg:
        pass

    class Blk:
        def __init__(self, buf):
            self.pBuffer = buf

    class Flexi:
        def __init__(self):
            self.log, self.bufs = [], {("in", 0): np.zeros(4, np.float32), ("out", 0): np.arange(4, dtype=np.float32)}

        def AmbaFlexiInit(self, cfg):
            self.log.append(("init", cfg.batchSize_requested, cfg.alloc_input, cfg.flexibin_path, cfg.comp_name))
            return 0

        def AmbaFlexiGetNnInputBufInfo(self, b, i):
            return Blk(self.bufs[("in", i)])

        def AmbaFlexiGetNnOutputBufInfo(self, b, i):
            return Blk(self.bufs[("out", i)])

        def AmbaFlexiRun(self, mode):
            self.log.append(("run", mode))
            return 0

    m = types.ModuleType("fake_amba")
    m.AmbaFlexi, m.AmbaFlexiCfg = Flexi, Cfg
    m.flexidag_trigger_type_t = types.SimpleNamespace(FD_TGR_MODE_BLOCK=42)
    return m


def test_backend_calls_the_sdk_like_the_cpp_wrapper_does():
    cfg = load_config(None, {"sdk": {"python_module": "fake_amba"}})
    be = AmbaSdkBackend(fake_module(), cfg.sdk)
    assert be.init("/x/v.flexibin", "vlm_vision_encoder") == 0
    assert be._obj.log[0] == ("init", 1, True, "/x/v.flexibin", "vlm_vision_encoder")
    be.input_buffer(0, np.float32, (4,))[...] = 7
    assert np.all(be._obj.bufs[("in", 0)] == 7)                       # a VIEW of the SDK buffer, not a copy
    assert be.output_buffer(0, np.float32, (2, 2)).tolist() == [[0, 1], [2, 3]]
    assert be.run() == 0 and be._obj.log[-1] == ("run", 42)           # FD_TGR_MODE_BLOCK resolved from the binding


def test_cache_hooks_are_called_only_when_configured():
    m = fake_module()
    m.flexidag_trigger_type_t = types.SimpleNamespace(FD_TGR_MODE_BLOCK=0)
    m.AmbaFlexi.CacheClean = lambda self: self.log.append(("clean",))
    cfg = load_config(None, {"sdk": {"api": {"cache_clean_before_run": "CacheClean"}}})
    be = AmbaSdkBackend(m, cfg.sdk)
    be.run()
    assert be._obj.log[0] == ("clean",)


def test_buffer_wrapping_supports_numpy_ctypes_addresses_and_rejects_short_or_readonly_buffers():
    base = np.arange(8, dtype=np.float32)
    assert as_array(base, np.float32, (2, 2), True).tolist() == [[0, 1], [2, 3]]
    raw = (ctypes.c_float * 4)(1, 2, 3, 4)
    assert as_array(ctypes.addressof(raw), np.float32, (4,), True).tolist() == [1, 2, 3, 4]      # integer address
    assert as_array(ctypes.cast(raw, ctypes.POINTER(ctypes.c_float)), np.float32, (4,), False).tolist() == [1, 2, 3, 4]
    assert as_array(memoryview(bytearray(16)), np.uint8, (16,), True).shape == (16,)
    with pytest.raises(ValueError):
        as_array(base, np.float32, (100,), True)
    with pytest.raises(ValueError):
        as_array(bytes(16), np.uint8, (16,), True)
    with pytest.raises(ValueError):
        as_array(0, np.float32, (4,), False)


def test_missing_sdk_gives_an_actionable_message_and_auto_falls_back_to_the_emulator():
    cfg = load_config(None, {"sdk": {"python_module": "definitely_not_installed_amba", "root": "/nowhere"}})
    with pytest.raises(SdkUnavailableError, match="sdk.root"):
        prepare_sdk(cfg)
    with pytest.raises(SdkUnavailableError):
        make_backend_factory(cfg, "sdk")
    _, name = make_backend_factory(cfg, "auto")
    assert name == "onnx_emulator"


def test_run_mode_falls_back_to_an_integer_when_the_enum_is_not_exposed():
    cfg = load_config(None, {"sdk": {"run_mode_fallback_value": 1}})
    assert resolve_run_mode(types.ModuleType("empty"), cfg.sdk) == 1
    with pytest.raises(SdkUnavailableError):
        resolve_run_mode(types.ModuleType("empty"), load_config(None).sdk)


# ------------------------------------------------------------------------------------------------ severity
def test_classify_uses_the_highest_severity_above_the_score_threshold():
    p = SeverityPlanner(load_config(None))
    assert p.classify([("boat", 0.9), ("person", 0.3)]) == "MEDIUM"      # the person is below min_score
    assert p.classify([("boat", 0.9), ("person", 0.8)]) == "CRITICAL"
    assert p.classify([("bench", 0.9)]) == "LOW"


def test_critical_never_waits_for_the_vlm_and_tight_budgets_fall_back_to_the_detector():
    p = SeverityPlanner(load_config(None))
    crit = p.plan("CRITICAL")
    assert crit.action == "detector_only" and crit.act_now
    tight = p.plan("HIGH", budget_ms=200)                                 # vision + 81 prefill steps alone exceed 200 ms
    assert tight.action == "detector_only" and "budget" in tight.reason
    assert p.plan("LOW").action == "vlm" and p.plan("LOW").max_new_tokens == 64


def test_token_budget_is_the_largest_that_fits_and_the_latency_model_learns():
    lm = LatencyModel(load_config(None).severity.latency)
    n = lm.max_tokens_within(3000)
    assert lm.estimate(n) <= 3000 < lm.estimate(n + 1)
    before = lm.step_ms
    lm.update({"vision_ms": 400.0, "prefill_ms": 81 * 40.0 + 17 * 2.0, "prompt_tokens": 81})
    assert lm.step_ms > before and lm.vision_ms > 100.0                   # moves toward the slower measurement
