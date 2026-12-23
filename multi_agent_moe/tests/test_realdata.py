import pytest

from mamoe import realdata
from mamoe.config import DatasetConfig


def test_caption_colour_is_read_directly_before_the_noun_with_up_to_two_words_between():
    n = realdata.NOUNS["bus"]
    assert realdata.caption_colors("A red double decker bus on a street", n) == {"red"}
    assert realdata.caption_colors("a bus that is red", n) == set()                  # colour after the noun: not trusted
    assert realdata.caption_colors("A red and white bus parked", n) == {"red", "white"}   # two colours: caller drops the object as mixed
    assert realdata.caption_colors("a grey bus", n) == {"gray"}
    assert realdata.caption_colors("a red car next to a bus", n) == set()            # the colour belongs to another noun


def test_gray_and_silver_are_treated_as_the_same_colour_but_white_is_strict():
    assert realdata.accepted_colors("silver") == {"gray", "silver"} == realdata.accepted_colors("gray")
    assert realdata.accepted_colors("white") == {"white"}


def test_huggingface_is_refused_unless_explicitly_allowed_and_even_then_not_implemented():
    with pytest.raises(RuntimeError, match="not used by default"):
        realdata.check_source(DatasetConfig(source="huggingface"))
    with pytest.raises(NotImplementedError):
        realdata.check_source(DatasetConfig(source="huggingface", allow_huggingface=True))
    realdata.check_source(DatasetConfig(source="coco_captions"))       # the default sources are fine
