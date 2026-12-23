"""The DEBATE: two (or more) independent agents talk directly to each other and finalise a shared answer."""
import pytest

from doubles import agent, scene
from mamoe.budget import Deadline
from mamoe.config import load_config
from mamoe.messages import Perf
from mamoe.system import MultiAgentSystem


def run(agents, aspects=("color",), with_caption=False, deadline=None, **cfg):
    config = load_config(None, {"routing": {"mode": cfg.pop("mode", "topk"), "k": cfg.pop("k", 2)}, **cfg})
    system = MultiAgentSystem(agents, config)
    return system, system.run(*scene(), list(aspects), with_caption=with_caption, deadline=deadline)


def count(rep, perf, topic=None):
    return sum(1 for m in rep.transcript if m.perf is perf and (topic is None or m.topic == topic))


def attr(rep, aspect="color"):
    return rep.regions[0].attributes[aspect]


def positions(rep):
    return [m.content for m in rep.transcript if m.perf is Perf.POSITION]


def test_agents_that_already_agree_do_not_debate():
    _, rep = run([agent("a", "red"), agent("b", "red")])
    assert attr(rep)["value"] == "red" and attr(rep)["debate_rounds"] == 0
    assert count(rep, Perf.DEBATE) == 0 and count(rep, Perf.STANCE) == 0


def test_a_disagreement_opens_a_debate_where_agents_message_each_other_directly():
    a, b = agent("a", "red", {"red": 0.8, "blue": 0.2}), agent("b", "blue", {"red": 0.55, "blue": 0.45})
    _, rep = run([a, b])
    stances = [m for m in rep.transcript if m.perf is Perf.STANCE]
    assert {(m.sender, m.recipient) for m in stances} == {("a", "b"), ("b", "a")}  # PEER TO PEER, not via a referee
    assert count(rep, Perf.DEBATE) == 2 and count(rep, Perf.POSITION) == 2


def test_the_agent_whose_own_knowledge_favours_the_peers_answer_concedes():
    a, b = agent("a", "red", {"red": 0.8, "blue": 0.2}), agent("b", "blue", {"red": 0.55, "blue": 0.45})
    _, rep = run([a, b])
    stance = {p["expert"]: p["stance"] for p in positions(rep)}
    assert stance == {"a": "HOLD", "b": "CONCEDE"}
    assert attr(rep)["value"] == "red" and attr(rep)["changed_their_mind"] == ["b"] and attr(rep)["debate_rounds"] == 1
    assert not attr(rep)["contested"] and sorted(attr(rep)["support"]) == ["a", "b"]


def test_stubborn_agents_gather_new_evidence_in_a_second_round_and_one_concedes():
    a = agent("a", "red", {"red": 0.9, "blue": 0.1})
    b = agent("b", "blue", {"red": 0.1, "blue": 0.9}, second_look={"red": 0.8, "blue": 0.2})  # on a second look B sees red
    _, rep = run([a, b])
    first = [p for p in positions(rep) if p["round"] == 1]
    assert {p["stance"] for p in first} == {"HOLD"}                      # nobody moved in round 1
    assert b.assess_calls == [1, 2] and a.assess_calls == [1, 2]        # round 2 = a second look
    assert attr(rep)["value"] == "red" and attr(rep)["debate_rounds"] == 2 and attr(rep)["changed_their_mind"] == ["b"]


def test_a_real_stalemate_between_two_agents_is_reported_as_contested_not_hidden():
    a, b = agent("a", "red", {"red": 0.95, "blue": 0.05}), agent("b", "blue", {"red": 0.05, "blue": 0.95})
    _, rep = run([a, b])
    r = attr(rep)
    assert r["contested"] and r["dissent"] and r["debate_rounds"] == 2 and r["changed_their_mind"] == []
    assert any("contested" in f for f in rep.regions[0].flags)


def test_a_juror_joins_a_final_round_when_two_agents_cannot_agree():
    a = agent("a", "red", {"red": 0.9, "blue": 0.1})
    b = agent("b", "blue", {"red": 0.1, "blue": 0.9})
    c = agent("c", "red", {"red": 0.9, "blue": 0.1}, comp=0.5)
    _, rep = run([a, b, c])
    r = attr(rep)
    assert rep.metrics["escalations"] == 1 and c.real_calls >= 1
    assert r["value"] == "red" and r["debate_rounds"] == 3 and r["dissent"][0]["expert"] == "b"
    assert sorted(set(r["support"])) == ["a", "c"]


def test_juror_can_be_disabled():
    a, b = agent("a", "red", {"red": 0.9, "blue": 0.1}), agent("b", "blue", {"red": 0.1, "blue": 0.9})
    c = agent("c", "red", comp=0.5)
    _, rep = run([a, b, c], aggregation={"escalate_on_stalemate": False})
    assert rep.metrics["escalations"] == 0 and c.real_calls == 0


def test_zero_debate_rounds_means_a_plain_weighted_vote():
    a, b = agent("a", "red"), agent("b", "blue", comp=0.6)
    _, rep = run([a, b], aggregation={"max_debate_rounds": 0})
    assert count(rep, Perf.DEBATE) == 0 and attr(rep)["value"] == "red"


def test_a_lone_low_confidence_agent_gets_a_peer_before_anything_is_decided():
    a, b = agent("a", "red", conf=0.3), agent("b", "red", comp=0.6)
    _, rep = run([a, b], k=1)
    assert rep.metrics["escalations"] == 1 and b.real_calls >= 1 and attr(rep)["value"] == "red"


def test_a_confident_trusted_peer_moves_a_less_sure_agent_while_it_keeps_its_own_ground():
    # opening votes are too close for a quick decision (weights .665 vs .52), so they debate
    a = agent("a", "red", {"red": 0.9, "blue": 0.1}, comp=0.7)
    b = agent("b", "blue", {"red": 0.4, "blue": 0.6}, comp=0.55)
    _, rep = run([a, b])
    stance = {p["expert"]: p["stance"] for p in positions(rep)}
    assert stance["a"] == "HOLD" and stance["b"] == "CONCEDE" and attr(rep)["value"] == "red"


def test_a_decisive_trusted_majority_skips_the_debate_entirely():
    a = agent("a", "red", {"red": 0.6, "blue": 0.4}, comp=0.9)
    b = agent("b", "blue", {"red": 0.4, "blue": 0.6}, comp=0.3)
    _, rep = run([a, b])                      # weights .855 vs .285 -> agreement .75 >= .6: no need to talk
    assert count(rep, Perf.DEBATE) == 0 and attr(rep)["value"] == "red" and attr(rep)["debate_rounds"] == 0


def test_debate_cost_is_charged_to_the_agents_who_did_the_assessing():
    a, b = agent("a", "red", {"red": 0.8, "blue": 0.2}), agent("b", "blue", {"red": 0.55, "blue": 0.45})
    _, rep = run([a, b])
    assert a.assessments == 1 and b.assessments == 1
    assert rep.metrics["stance_messages"] == 2 and rep.metrics["conversions"] == 1 and rep.metrics["jobs_with_debate"] == 1


# ------------------------------------------------------------------------------------------ latency budget
def fake_clock(budget_ms, elapsed_s):
    t = {"now": 0.0}
    deadline = Deadline(budget_ms, clock=lambda: t["now"])
    t["now"] = elapsed_s
    return deadline


def test_under_an_expired_budget_only_cheap_agents_are_awarded_and_the_result_is_flagged_degraded():
    slow = agent("slow", "red", cost=500)
    cheap = agent("cheap", "blue", comp=0.6, cost=5)
    _, rep = run([slow, cheap], deadline=fake_clock(100, 5.0))
    assert slow.real_calls == 0 and cheap.real_calls == 1
    assert attr(rep)["value"] == "blue" and attr(rep)["degraded"] and rep.metrics["degraded_jobs"] == 1
    assert any("latency budget" in f for f in rep.regions[0].flags)


def test_the_debate_is_skipped_when_too_little_budget_remains_and_the_decision_says_so():
    a, b = agent("a", "red", {"red": 0.9, "blue": 0.1}), agent("b", "blue", {"red": 0.1, "blue": 0.9})
    _, rep = run([a, b], deadline=fake_clock(600, 0.3))  # 300 ms left < min_debate_budget_ms (400)
    assert count(rep, Perf.STANCE) == 0 and attr(rep)["degraded"] and attr(rep)["debate_rounds"] == 0


def test_with_plenty_of_budget_nothing_is_degraded():
    a, b = agent("a", "red", {"red": 0.8, "blue": 0.2}), agent("b", "blue", {"red": 0.55, "blue": 0.45})
    _, rep = run([a, b], deadline=fake_clock(60_000, 0.0))
    assert not attr(rep)["degraded"] and rep.metrics["degraded_jobs"] == 0


def test_transcript_reads_like_a_conversation():
    from mamoe.report import describe_message

    a, b = agent("a", "red", {"red": 0.8, "blue": 0.2}), agent("b", "blue", {"red": 0.55, "blue": 0.45})
    _, rep = run([a, b])
    text = "\n".join(describe_message(m) for m in rep.transcript)
    assert "I lean 'red'" in text and "CONCEDE (blue -> red)" in text and "HOLD" in text and "converted=['b']" in text
