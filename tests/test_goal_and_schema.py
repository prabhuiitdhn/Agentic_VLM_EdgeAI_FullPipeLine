import pytest

from edgevlm.agent.geometry import describe_position
from edgevlm.agent.goal import RuleGoalParser
from edgevlm.core.types import BBox
from edgevlm.detection.coco import COCO80
from edgevlm.detection.label_resolver import LabelResolver
from edgevlm.vlm.answers import clean_answer, is_none_answer, parse_yes_no, valid_caption
from edgevlm.vlm.prompts import PromptBuilder


@pytest.fixture()
def resolver():
    return LabelResolver(COCO80)


@pytest.mark.parametrize(
    "phrase,expected,method",
    [
        ("cup", {"cup"}, "exact"),
        ("mugs", {"cup"}, "synonym"),
        ("vehicles", {"car", "truck", "bus"}, "synonym"),
        ("persons", {"person"}, "exact"),
        ("red coffee mug", {"cup"}, "synonym"),
        ("bottel", {"bottle"}, "fuzzy"),
        ("screwdriver", set(), "none"),
    ],
)
def test_resolver(resolver, phrase, expected, method):
    result = resolver.resolve(phrase)
    assert set(result.labels) == expected and result.method == method


@pytest.mark.parametrize(
    "prompt,targets,unresolved,aspects",
    [
        ("Find the cups and describe their color and condition", {"cup"}, [], {"color", "condition"}),
        ("detect people and cars", {"person", "car"}, [], None),
        ("find the screwdriver and the cup", {"cup"}, ["screwdriver"], None),
        ("Is there a laptop on the table?", {"laptop", "dining table"}, [], None),
        ("what is in this picture", set(), [], None),
    ],
)
def test_goal_parser(resolver, prompt, targets, unresolved, aspects):
    task = RuleGoalParser(resolver).parse(prompt)
    assert set(task.targets) == targets and task.unresolved == unresolved
    if aspects:
        assert set(task.aspects) == aspects
    assert task.aspects  # always has at least the defaults


def test_clean_answer_strips_small_model_noise():
    assert clean_answer('  "Red." ') == "Red"
    assert clean_answer("blue  and\n green!") == "blue and green"


@pytest.mark.parametrize("raw,expected", [("Yes.", True), ("No", False), ("yeah sure", True), ("maybe", None), ("", None)])
def test_parse_yes_no(raw, expected):
    assert parse_yes_no(raw) is expected


def test_none_answers_and_caption_validity():
    assert is_none_answer("Nothing") and is_none_answer("none") and not is_none_answer("STOP")
    # real SmolVLM-256M outputs that carry no information:
    for useless in ("Person.", "1.", "Stop."):
        assert not valid_caption(useless)
    assert valid_caption("In this image there is a blue circle and a red square.")


def test_prompts_are_short_questions_and_position_is_not_asked():
    assert PromptBuilder.vlm_aspects(["color", "position", "color", "condition"]) == ["color", "condition"]
    question, tokens = PromptBuilder.aspect_question("color", "cup")
    assert "cup" in question and tokens <= 8
    assert "cup" not in PromptBuilder.caption_prompt("cup")  # label hint biased the caption in real tests
    assert "cup" in PromptBuilder.caption_prompt("cup", strict=True)


@pytest.mark.parametrize(
    "box,expected",
    [((0, 0, 50, 50), "upper left"), ((250, 100, 300, 140), "right"), ((140, 0, 180, 30), "upper center"),
     ((140, 100, 180, 140), "center of the image"), ((10, 200, 60, 239), "lower left")],
)
def test_position_is_geometric(box, expected):
    assert describe_position(BBox(*box), 320, 240) == expected
