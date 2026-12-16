import pytest

from edgevlm.cli import main
from edgevlm.core.config import load_config
from edgevlm.core.errors import ConfigError


def test_defaults_validate_and_point_at_the_real_vlm():
    cfg = load_config("configs/default.yaml")
    assert cfg.vlm.model_dir.endswith("SmolVLM-256M-Instruct") and cfg.vlm.backend == "smolvlm_onnx"
    assert cfg.resolve("models/x.onnx").is_absolute()
    assert cfg.vlm.vision_variant == "" and cfg.vlm.decoder_variant == "_q4"
    tiny = load_config("configs/tiny_device.yaml")
    assert tiny.vlm.decoder_variant == "_q4" and tiny.runtime.intra_op_threads == 2


def test_typo_in_config_fails_loudly():
    with pytest.raises(ConfigError):
        load_config(None, {"detector": {"conf_treshold": 0.3}})


def test_unknown_backend_lists_alternatives(config):
    from edgevlm.core.registry import VLMS
    import edgevlm.pipeline.factory  # noqa: F401  (registers backends)

    with pytest.raises(ConfigError, match="Available"):
        VLMS.create("nope", config=config)


def test_doctor_reports_missing_detector_with_a_fix(capsys, tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("detector:\n  model_path: " + (tmp_path / "missing.onnx").as_posix() + "\n")
    code = main(["doctor", "--config", str(cfg)])
    out = capsys.readouterr().out
    assert code == 1 and "detector model" in out and "fix:" in out and "NOT READY" in out
