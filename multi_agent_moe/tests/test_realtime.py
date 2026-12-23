import numpy as np
import pytest

from doubles import agent
from mamoe.blackboard import Region
from mamoe.config import load_config
from mamoe.realtime import RealtimePipeline, TemporalCache, crop_signature, run_stream, synthetic_stream
from mamoe.system import MultiAgentSystem

BOX = (10.0, 10.0, 60.0, 60.0)


def frame(patch=(0, 0, 200)):
    img = np.full((100, 100, 3), 128, np.uint8)
    img[10:60, 10:60] = patch
    return img


def provider(image):
    return [Region(1, "car", BOX)]


def make(agents=None, ttl=15, budget=None, use_cache=True):
    agents = agents or [agent("a", "red"), agent("b", "red", comp=0.6)]
    system = MultiAgentSystem(agents, load_config(None))
    pipe = RealtimePipeline(system, ["color"], provider, frame_budget_ms=budget, cache=TemporalCache(ttl_frames=ttl) if use_cache else None)
    pipe.start()
    return pipe, agents


def feed(pipe, frames, wait_each=True):
    for i, f in enumerate(frames):
        pipe.submit(i, f)
        if wait_each:
            pipe.drain(5)
    pipe.drain(10)
    pipe.stop()


# ----------------------------------------------------------------------------------------- the temporal cache
def test_cache_hits_on_same_label_overlapping_box_and_similar_colour_and_follows_the_object():
    c = TemporalCache(ttl_frames=10)
    sig = crop_signature(frame(), BOX)
    c.store(0, "car", BOX, sig, {"color": "red"}, "a car")
    assert c.lookup(1, "car", BOX, sig).attributes == {"color": "red"}
    assert c.lookup(1, "person", BOX, sig) is None                                    # other class
    assert c.lookup(1, "car", (200, 200, 250, 250), sig) is None                      # elsewhere
    assert c.lookup(1, "car", BOX, (sig[0] + 80, sig[1], sig[2])) is None             # object changed colour
    assert c.lookup(1, "car", (20.0, 10.0, 70.0, 60.0), sig) is not None              # moved a little: still the same object
    assert c.lookup(10, "car", BOX, sig) is None                                      # too old: forces re-verification


# ------------------------------------------------------------------------------------------------ the pipeline
def test_a_steady_scene_costs_one_agent_run_and_the_rest_come_from_the_cache():
    pipe, agents = make()
    feed(pipe, [frame()] * 5)
    s = pipe.summary(1.0, 0.1)
    assert s["frames_processed"] == 5 and s["agent_runs"] == 1 and s["cache_hit_rate"] == 0.8
    assert agents[0].real_calls == 1 and [r.regions[0]["source"] for r in sorted(pipe.results, key=lambda r: r.frame_id)] == ["agents"] + ["cache"] * 4


def test_a_changed_object_is_re_analysed():
    pipe, agents = make()
    feed(pipe, [frame(), frame(), frame((200, 0, 0)), frame((200, 0, 0))])  # red, red, blue, blue
    assert agents[0].real_calls == 2 and pipe.summary(1, 0.1)["agent_runs"] == 2


def test_cached_answers_expire_after_ttl_frames():
    pipe, agents = make(ttl=3)
    feed(pipe, [frame()] * 4)
    assert agents[0].real_calls == 2  # frame 0 computed, frames 1-2 cached, frame 3 recomputed


def test_when_the_worker_is_busy_the_oldest_pending_frame_is_dropped_and_the_newest_always_survives():
    slow = [agent("a", "red", delay=0.15), agent("b", "red", comp=0.6, delay=0.15)]
    pipe, _ = make(slow, use_cache=False)
    for i in range(6):
        pipe.submit(i, frame())      # a camera that does not wait for the worker
    pipe.drain(10)
    pipe.stop()
    s = pipe.summary(1.0, 0.1)
    done_ids = {r.frame_id for r in pipe.results if not r.dropped}
    assert s["frames_dropped"] >= 3 and s["frames_processed"] + s["frames_dropped"] == 6 and 5 in done_ids


def test_a_degraded_answer_is_flagged_and_not_cached_so_a_later_frame_retries():
    slow_expensive = agent("slow", "red", cost=5000)    # its estimated cost does not fit a 100 ms budget
    cheap = agent("cheap", "red", comp=0.6, cost=5)
    pipe, agents = make([slow_expensive, cheap], budget=100)
    feed(pipe, [frame()] * 3)
    done = sorted(pipe.results, key=lambda r: r.frame_id)
    assert all(r.degraded and r.regions[0]["source"] == "agents" for r in done)   # never cached, so never served from the cache
    assert cheap.real_calls == 3 and slow_expensive.real_calls == 0


def test_latency_is_measured_from_arrival_and_includes_queueing():
    pipe, _ = make([agent("a", "red", delay=0.05), agent("b", "red", comp=0.6, delay=0.05)], use_cache=False)
    feed(pipe, [frame()] * 2, wait_each=False)
    done = sorted((r for r in pipe.results if not r.dropped), key=lambda r: r.frame_id)
    assert all(r.latency_ms >= r.mixture_ms > 0 for r in done) and done[0].queue_ms is not None


def test_run_stream_feeds_frames_at_a_fixed_rate_and_reports_a_summary():
    pipe, _ = make()
    frames = synthetic_stream([frame()], frames=6, noise=2.0)
    s = run_stream(pipe, frames, fps=20, slo_ms=5000)
    assert s["frames_processed"] + s["frames_dropped"] == 6 and s["slo_misses"] == 0 and s["end_to_end_latency_ms"]["p95"] >= s["end_to_end_latency_ms"]["p50"]
    assert s["cache_hit_rate"] is not None and 0 <= s["cores_busy"]


def test_synthetic_stream_switches_scenes():
    a, b = frame(), frame((0, 200, 0))
    ids = list(synthetic_stream([a, b], frames=6, switch_every=3, noise=0))
    assert [i for i, _ in ids] == list(range(6)) and np.array_equal(ids[0][1], a) and np.array_equal(ids[3][1], b)
