import numpy as np
import pytest

from doubles import agent, scene
from mamoe.bus import Agent, BusError, MessageBus
from mamoe.claims import Claim, fuse, similarity
from mamoe.colors import color_similarity, normalize_color, pixel_color_histogram, top_color
from mamoe.config import load_config
from mamoe.experts.confidence import ProbedSession, sequence_confidence
from mamoe.messages import Perf
from mamoe.report import render_mermaid, render_transcript_md
from mamoe.system import MultiAgentSystem


def claim(expert, value, conf=0.9, aspect="color"):
    return Claim(f"1:{aspect}", 1, aspect, expert, value, conf)


# ---------------------------------------------------------------------------------------------- fusion maths
def test_fuse_majority_and_dissent():
    f = fuse("color", [claim("a", "red"), claim("b", "red"), claim("c", "blue")], {"a": .7, "b": .7, "c": .7})
    assert f.value == "red" and f.support == ["a", "b"] and f.dissent[0]["expert"] == "c" and 0.6 < f.agreement < 0.7


def test_fuse_neighbour_colours_give_partial_agreement():
    f = fuse("color", [claim("a", "white"), claim("b", "silver")], {"a": .7, "b": .7})
    assert f.agreement == pytest.approx(0.75, abs=0.01)
    assert color_similarity("white", "silver") == 0.5 and color_similarity("red", "blue") == 0.0


def test_fuse_ignores_abstentions_and_handles_empty():
    f = fuse("color", [claim("a", "red"), claim("b", "", 0.0)], {"a": .7, "b": .7})
    assert f.value == "red" and f.abstained == ["b"] and f.agreement == 1.0
    assert fuse("color", [claim("b", "", 0.0)], {}).value is None


def test_text_similarity_for_non_colour_aspects():
    assert similarity("text", "coca cola", "coca cola") == 1.0 and similarity("text", "coca cola zero", "coca cola") == 0.5
    assert similarity("position", "left", "right") == 0.0


# ------------------------------------------------------------------------------------------------ colours
def test_normalize_color_words():
    assert normalize_color("White and brown t-shirt") == ["white", "brown"]
    assert normalize_color("Dark navy") == ["blue"] and normalize_color("grey") == ["gray"] and normalize_color("none") == []


@pytest.mark.parametrize("bgr,expected", [
    ((0, 0, 200), "red"), ((0, 220, 220), "yellow"), ((0, 180, 0), "green"), ((200, 0, 0), "blue"), ((10, 10, 10), "black"),
    ((250, 250, 250), "white"), ((170, 170, 170), "silver"), ((100, 100, 100), "gray"), ((20, 60, 110), "brown"), ((120, 50, 160), "purple")])
def test_pixel_colour_classification(bgr, expected):
    crop = np.zeros((60, 60, 3), np.uint8)
    crop[:] = bgr
    name, share = top_color(pixel_color_histogram(crop))
    assert name == expected and share > 0.95


def test_pixel_histogram_ignores_border_background():
    crop = np.full((100, 100, 3), 128, np.uint8)
    crop[20:80, 20:80] = (0, 0, 200)
    assert top_color(pixel_color_histogram(crop))[0] == "red"


# ------------------------------------------------------------------------------------------------- the bus
class Echo(Agent):
    groups = frozenset({"g"})

    def __init__(self, name):
        super().__init__(name)
        self.got = []

    def handle(self, msg):
        self.got.append(msg.id)


def test_bus_fifo_group_broadcast_excludes_sender_and_validates():
    bus = MessageBus(max_messages=3)
    a, b, c = (bus.register(Echo(n)) for n in "abc")
    bus.send("a", "@g", Perf.INFORM, "x")
    bus.send("b", "c", Perf.INFORM, "y")
    assert bus.run() == 2 and a.got == [] and b.got == [1] and c.got == [1, 2]
    with pytest.raises(BusError, match="unknown recipient"):
        bus.send("a", "zzz", Perf.INFORM, "x")
    bus.send("a", "b", Perf.INFORM, "z")
    with pytest.raises(BusError, match="cap"):
        bus.send("a", "b", Perf.INFORM, "boom")


# --------------------------------------------------------------------------- routing and the rest of the flow
def run(experts, mode="topk", k=2, aspects=("color",), n_regions=1, **overrides):
    config = load_config(None, {"routing": {"mode": mode, "k": k}, **overrides})
    system = MultiAgentSystem(experts, config)
    image, regions = scene(n_regions)
    return system, system.run(image, regions, list(aspects))


def test_sparse_gating_skips_experts_that_are_not_awarded():
    a, b, c = agent("a", "red"), agent("b", "red", comp=0.6), agent("c", "red", comp=0.5)
    _, rep = run([a, b, c])
    assert rep.regions[0].attributes["color"]["value"] == "red" and c.real_calls == 0
    assert {m.perf.value for m in rep.transcript} >= {"TASK", "REQUEST", "CFP", "BID", "EXPECT", "AWARD", "INFORM", "DECISION", "FEEDBACK", "DONE"}


def test_dense_mode_calls_every_competent_expert():
    experts = [agent("a", "red"), agent("b", "red"), agent("c", "red")]
    run(experts, mode="dense")
    assert all(e.real_calls >= 1 for e in experts)


def test_gate_prefers_cheap_expert_when_competence_is_equal():
    slow, fast, third = agent("slow", "red", cost=2000), agent("fast", "red", cost=50), agent("third", "red", cost=900)
    run([slow, fast, third], k=1)
    assert fast.real_calls == 2 and slow.real_calls == 0 and third.real_calls == 0  # colour + caption


def test_single_mode_is_a_pure_ablation_with_no_debate():
    a, b = agent("a", "red", conf=0.2), agent("b", "blue")
    _, rep = run([a, b], mode="single:a", aggregation={"max_debate_rounds": 0})
    assert b.real_calls == 0 and rep.regions[0].attributes["color"]["value"] == "red" and rep.metrics["stance_messages"] == 0


def test_gate_learns_to_distrust_a_habitual_dissenter():
    liar, g1, g2 = agent("liar", "blue"), agent("g1", "red"), agent("g2", "red")
    system, _ = run([liar, g1, g2], mode="dense")
    for _ in range(3):
        system.run(*scene(), ["color"], with_caption=False)
    rel = system.reliability
    assert rel.factor("liar", "color", 0.7) < rel.factor("g1", "color", 0.7)
    system.cfg.routing.mode, system.cfg.routing.k = "topk", 2
    before = liar.real_calls
    system.run(*scene(), ["color"], with_caption=False)
    assert liar.real_calls == before


def test_frozen_gate_does_not_learn():
    system, _ = run([agent("a", "red"), agent("b", "red"), agent("c", "blue")], mode="dense", reliability={"strength": 1e9})
    assert system.reliability.factor("c", "color", 0.7) == pytest.approx(0.7, abs=1e-6)


def test_aspect_nobody_can_answer_is_reported_not_crashed():
    _, rep = run([agent("a", "red")], aspects=("color", "weight"))
    assert rep.regions[0].attributes["weight"]["value"] is None and rep.regions[0].attributes["color"]["value"] == "red"


def test_critic_prefers_caption_consistent_with_fused_colour():
    a = agent("a", "yellow", caption="A red car parked outside")
    b = agent("b", "yellow", comp=.6, caption="A yellow taxi on the street")
    _, rep = run([a, b])
    assert rep.regions[0].caption == "A yellow taxi on the street" and rep.regions[0].flags == []


def test_critic_flags_contradiction_and_synthesises_when_no_valid_caption():
    _, rep = run([agent("a", "yellow", caption="A red car parked outside"), agent("b", "yellow", comp=.6, caption="Car.")])
    assert any("says ['red']" in f for f in rep.regions[0].flags)
    _, rep2 = run([agent("c", "green", caption="Car.")])
    assert rep2.regions[0].synthesized and rep2.regions[0].caption.startswith("A green car")


def test_transcript_and_mermaid_render():
    _, rep = run([agent("a", "red"), agent("b", "red")])
    assert "| CFP |" in render_transcript_md(rep) and render_mermaid(rep, job="1:color").startswith("sequenceDiagram")


def test_many_regions_all_get_decisions():
    _, rep = run([agent("a", "red"), agent("b", "red")], n_regions=4)
    assert [r.attributes["color"]["value"] for r in rep.regions] == ["red"] * 4


# ----------------------------------------------------------------------------------- confidence probing
class FakeSession:
    input_names = ["x"]

    def run(self, feeds, output_names=None):
        return [np.array([[[0.0, 0.0, 10.0, 0.0]]]), "kv"]


def test_probe_records_max_softmax_first_logits_and_forwards_attributes():
    p = ProbedSession(FakeSession())
    assert p.input_names == ["x"]
    p.run({})
    p.run({})
    assert p.token_probs[0] == pytest.approx(np.exp(10) / (np.exp(10) + 3), rel=1e-6)
    assert p.first_logits is not None and p.first_logits.shape == (4,)  # only the FIRST step's logits are kept
    assert sequence_confidence([0.9, 0.5, 0.1], 2) == pytest.approx(np.sqrt(0.45)) and sequence_confidence([0.9], 0) == 0.0
    p.reset()
    assert p.first_logits is None and p.token_probs == []


def test_config_typos_fail():
    with pytest.raises(Exception):
        load_config(None, {"routing": {"modee": "topk"}})
