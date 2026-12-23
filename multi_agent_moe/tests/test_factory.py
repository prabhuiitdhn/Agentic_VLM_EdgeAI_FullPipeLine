from pathlib import Path
from types import SimpleNamespace as NS

from mamoe import adapters
from mamoe.config import load_config
from mamoe.factory import build_experts

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_two_vlm_experts_with_identical_weights_share_one_loaded_model(monkeypatch):
    loads = []

    def fake_load(model_dir, vision, embed, decoder, threads):
        loads.append((vision, embed, decoder))
        vlm = NS(_decoder=NS(run=lambda *a, **k: []), _processor=None)
        return vlm, NS(counter=lambda name: 0)

    monkeypatch.setattr(adapters, "find_vlm_dir", lambda configured="": "dir")
    monkeypatch.setattr(adapters, "load_vlm", fake_load)
    experts = build_experts(load_config(CONFIG))
    vlms = [e for e in experts if e.kind == "vlm"]
    assert len(vlms) == 2 and len(loads) == 1
    assert vlms[0].vlm is vlms[1].vlm and vlms[0].style != vlms[1].style  # same weights, different prompt style
