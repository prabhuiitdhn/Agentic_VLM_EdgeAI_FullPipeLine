import math

import pytest

from mamoe.beliefs import combine_looks, geometric_pool, normalize_belief, preferred, revise


def test_normalize_adds_a_floor_so_nothing_is_ever_certain():
    b = normalize_belief({"red": 1.0}, ["red", "blue"])
    assert sum(b.values()) == pytest.approx(1.0) and b["blue"] > 0 and b["red"] > b["blue"]


def test_preferred_breaks_ties_towards_the_earlier_candidate():
    assert preferred({"red": 0.5, "blue": 0.5}) == "red" and preferred({"red": 0.2, "blue": 0.8}) == "blue"


def test_geometric_pool_is_a_normalised_log_opinion_pool():
    keys = ["a", "b"]
    p = geometric_pool({"x": {"a": 0.8, "b": 0.2}, "y": {"a": 0.5, "b": 0.5}}, {"x": 0.5, "y": 0.5}, keys)
    expected = [math.sqrt(0.8 * 0.5), math.sqrt(0.2 * 0.5)]
    assert p["a"] == pytest.approx(expected[0] / sum(expected)) and sum(p.values()) == pytest.approx(1.0)


def test_stubbornness_one_never_moves_and_zero_adopts_the_trust_weighted_pool():
    keys = ["red", "blue"]
    me, peer = {"red": 0.9, "blue": 0.1}, {"red": 0.1, "blue": 0.9}
    beliefs, trust = {"me": me, "peer": peer}, {"me": 1.0, "peer": 1.0}
    assert revise("me", beliefs, trust, 1.0, keys)["red"] == pytest.approx(0.9)
    pooled = geometric_pool(beliefs, {"me": 0.5, "peer": 0.5}, keys)
    assert revise("me", beliefs, trust, 0.0, keys)["red"] == pytest.approx(pooled["red"])
    assert revise("me", beliefs, trust, 0.0, keys)["red"] == pytest.approx(0.5)  # equal trust, opposite certainty -> a draw


def test_a_peer_you_trust_moves_you_more_than_one_you_do_not():
    keys = ["red", "blue"]
    me, peer = {"red": 0.3, "blue": 0.7}, {"red": 0.9, "blue": 0.1}
    trusted = revise("me", {"me": me, "peer": peer}, {"me": 0.3, "peer": 0.9}, 0.5, keys)["red"]
    ignored = revise("me", {"me": me, "peer": peer}, {"me": 0.9, "peer": 0.3}, 0.5, keys)["red"]
    assert trusted > ignored > me["red"] * 0.9  # both move towards the peer; the trusted peer moves me further


def test_second_look_averages_old_and_new_evidence():
    keys = ["red", "blue"]
    merged = combine_looks({"red": 0.8, "blue": 0.2}, {"red": 0.2, "blue": 0.8}, keys)
    assert merged["red"] == pytest.approx(0.5)
