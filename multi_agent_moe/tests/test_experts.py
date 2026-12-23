import numpy as np
import pytest

from mamoe.blackboard import Blackboard, Region
from mamoe.experts.classical import GeometryExpert, PixelExpert, image_quality
from mamoe.experts.confidence import ProbedSession, option_probabilities
from mamoe.experts.vlm_expert import VlmExpert


class FakeTokenizer:
    """Maps a word to a fake id; capitalised and space-prefixed variants map to the same id, as in a real BPE vocabulary."""
    VOCAB = {"red": 11, "blue": 12, "yellow": 13, "white": 14, "silver": 14}  # silver and white COLLIDE on purpose

    def encode(self, text, add_special_tokens=False):
        word = text.strip().lower()
        return [self.VOCAB[word]] if word in self.VOCAB else []


class FakeVlm:
    """Pretends to be SmolVlmOnnx: records prompts, and exposes next-token logits through the probe like the real decoder does."""

    def __init__(self, answers, logit_for=None):
        self.answers, self.calls, self.probe, self.logit_for = answers, [], None, logit_for or {}

    def describe(self, image, prompt, max_new_tokens=96):
        self.calls.append(prompt)
        if self.probe is not None:
            self.probe.token_probs = [0.9, 0.9, 0.2]
            logits = np.zeros(32, np.float32)
            for token_id, value in self.logit_for.items():
                logits[token_id] = value
            self.probe.first_logits = logits
        for key, ans in self.answers.items():
            if key in prompt:
                return ans
        return "unknown"


def board(color=(0, 0, 200)):
    img = np.full((100, 100, 3), 128, np.uint8)
    img[20:80, 20:80] = color
    return Blackboard(img, [Region(1, "car", (20.0, 20.0, 80.0, 80.0))])


def expert(answers, style="standard", padding=0.0, logit_for=None, tokenizer=None):
    vlm = FakeVlm(answers, logit_for)
    probe = ProbedSession(type("S", (), {"run": lambda s, f, o=None: [np.zeros((1, 1, 2))]})())
    vlm.probe = probe
    ticks = iter(range(0, 1000, 2))
    e = VlmExpert("v", vlm, probe, lambda: next(ticks), style, padding, tokenizer=tokenizer)
    e.board = board()
    return e, vlm


# ------------------------------------------------------------------------------------ the VLM agent's opening answer
def test_vlm_expert_normalises_colour_and_reports_token_confidence():
    e, _ = expert({"main color": "Red."})
    claim = e.answer(e.board.regions[1], "color")
    assert claim.value == "red" and claim.confidence == pytest.approx((0.9 * 0.9) ** 0.5, rel=1e-6)  # stop-step prob excluded


def test_vlm_expert_abstains_when_no_colour_word_and_marks_two_colours_ambiguous():
    e, _ = expert({"main color": "shiny"})
    assert e.answer(e.board.regions[1], "color").abstained
    e2, _ = expert({"main color": "White and brown"})
    c2 = e2.answer(e2.board.regions[1], "color")
    assert c2.value == "white" and c2.evidence["also"] == ["brown"] and c2.confidence < 0.81


def test_memoisation_serves_repeat_questions_free_but_keeps_charged_latency():
    e, vlm = expert({"main color": "red"})
    r = e.board.regions[1]
    first, again = e.answer(r, "color"), e.answer(r, "color")
    assert len(vlm.calls) == 1 and e.memo_hits == 1 and again.charged_ms == first.charged_ms


def test_styles_use_different_wording_and_padding_changes_the_view():
    std, v1 = expert({"color": "red"}, "standard")
    alt, v2 = expert({"color": "red"}, "alt", padding=0.2)
    std.answer(std.board.regions[1], "color")
    alt.answer(alt.board.regions[1], "color")
    assert v1.calls[0] != v2.calls[0] and std.board.crop(1, 0.0).shape != alt.board.crop(1, 0.2).shape


# -------------------------------------------------------- judging candidates with the agent's OWN knowledge (debate)
def test_option_probabilities_are_next_token_probabilities_normalised_over_the_options():
    logits = np.zeros(32, np.float32)
    logits[11], logits[12] = 3.0, 1.0   # red much more likely than blue
    p = option_probabilities(logits, FakeTokenizer(), ["red", "blue"])
    assert p["red"] == pytest.approx(np.exp(3) / (np.exp(3) + np.exp(1))) and sum(p.values()) == pytest.approx(1.0)


def test_options_that_share_a_first_token_are_reported_as_ambiguous():
    assert option_probabilities(np.zeros(32, np.float32), FakeTokenizer(), ["white", "silver"]) is None


def test_vlm_assess_reads_its_own_probabilities_and_one_token_is_enough():
    e, vlm = expert({"main color": "x"}, logit_for={11: 3.0, 12: 1.0}, tokenizer=FakeTokenizer())
    belief, reason, ms = e.assess(e.board.regions[1], "color", ["red", "blue"], look=1)
    assert belief["red"] > 0.8 > 0.5 > belief["blue"] and "red 0.8" in reason and ms >= 0.0
    assert e.tokens == 1  # one prefill and ONE token: judging a candidate is cheap


def test_second_look_presents_the_options_in_reversed_order_to_cancel_position_bias():
    e, vlm = expert({"main color": "x"}, logit_for={11: 1.0, 12: 1.0}, tokenizer=FakeTokenizer())
    e.assess(e.board.regions[1], "color", ["red", "blue"], look=1)
    e.assess(e.board.regions[1], "color", ["red", "blue"], look=2)
    assert "red or blue" in vlm.calls[0] and "blue or red" in vlm.calls[1]


def test_ambiguous_tokens_fall_back_to_the_text_answer():
    e, vlm = expert({"white or silver": "White."}, tokenizer=FakeTokenizer())
    belief, reason, _ = e.assess(e.board.regions[1], "color", ["white", "silver"], look=1)
    assert belief["white"] > belief["silver"]


def test_assessments_are_memoised_per_prompt():
    e, vlm = expert({"main color": "x"}, logit_for={11: 3.0}, tokenizer=FakeTokenizer())
    e.assess(e.board.regions[1], "color", ["red", "blue"], 1)
    e.assess(e.board.regions[1], "color", ["red", "blue"], 1)
    assert len(vlm.calls) == 1 and e.memo_hits == 1


# --------------------------------------------------------------------------------------- the classical agents
def test_pixel_agent_judges_candidates_by_measured_pixel_share():
    px = PixelExpert("pixel", quality_aware=False)
    px.board = board((0, 0, 200))  # a red object
    belief, reason, _ = px.assess(px.board.regions[1], "color", ["red", "blue"], 1)
    assert belief["red"] > 0.9 and "red 100%" in reason and px.competence("text") == 0.0


def test_pixel_agent_distrusts_its_own_measurement_in_the_dark():
    dark = np.full((100, 100, 3), 25, np.uint8)
    dark[20:80, 20:80] = (0, 0, 60)  # a very dark red object in a very dark scene
    bright = board((0, 0, 200))
    bright.image[:12, :] = 255       # real contrast: white and black bands give a wide dynamic range
    bright.image[-12:, :] = 0
    px = PixelExpert("pixel", quality_aware=True)
    px.board = Blackboard(dark, list(bright.regions.values()))
    flat, why, _ = px.assess(px.board.regions[1], "color", ["red", "blue"], 1)
    px2 = PixelExpert("pixel", quality_aware=True)
    px2.board = bright
    sure, why2, _ = px2.assess(px2.board.regions[1], "color", ["red", "blue"], 1)
    assert max(flat.values()) < max(sure.values()) and "distrust" in why and "distrust" not in why2
    assert image_quality(dark)["quality"] == 0.0 and image_quality(bright.image)["quality"] == 1.0
    assert px.competence_for(px.board.regions[1], "color")[0] < 0.15 < px2.competence_for(px2.board.regions[1], "color")[0]


def test_quality_is_recomputed_for_every_new_frame_even_if_the_old_array_was_freed():
    px = PixelExpert("pixel", quality_aware=True)
    region = Region(1, "car", (20.0, 20.0, 80.0, 80.0))
    qualities = []
    for level in (25, 128, 25):                       # dark, then a frame with contrast, then dark again
        img = np.full((100, 100, 3), level, np.uint8)
        if level == 128:
            img[:12, :] = 255
            img[-12:, :] = 0
        px.board = Blackboard(img, [region])
        qualities.append(px.competence_for(region, "color")[0])
        del img                                       # frees the array: a later one may reuse its id()
    assert qualities[1] > 0.5 > qualities[0] and qualities[2] == qualities[0]


def test_geometry_agent_is_exact_and_has_no_opinion_on_colour():
    b = board()
    geo = GeometryExpert("geometry")
    geo.board = b
    r = b.regions[1]
    assert geo.answer(r, "position").value == "center" and geo.answer(r, "size").value == "large"
    assert geo.competence("color") == 0.0 and geo.assess(r, "color", ["red", "blue"], 1)[0] == {"red": 0.5, "blue": 0.5}
