import numpy as np
import pytest

from doubles import MockDetector, MockVLM
from conftest import det
from edgevlm.core.config import load_config
from edgevlm.core.interfaces import Planner
from edgevlm.core.types import Action
from edgevlm.detection.coco import COCO80
from edgevlm.pipeline.factory import build_app


def make_app(detections, vlm=None, **agent_overrides):
    cfg = load_config(None, {"agent": agent_overrides})
    detector = MockDetector(COCO80, detections)
    return build_app(cfg, detector=detector, vlm=vlm or MockVLM()), detector


def tools_used(report):
    return [s.action.tool for s in report.steps]


def test_happy_path_detect_select_describe_finish(blank_image):
    app, _ = make_app([det("cup", 0.9, (10, 10, 110, 110), 41)])
    report = app.agent.run("find the cups and describe their color", blank_image)
    assert tools_used(report) == ["detect", "select_objects", "describe_object", "finish"]
    assert report.descriptions[0].attributes["color"] == "Red"  # grounded in pixels by the mock VLM
    assert "described 1" in report.final_summary and report.metrics["vlm_calls"] == 1


def test_reflection_lowers_confidence_when_nothing_found(blank_image):
    app, detector = make_app([det("cup", 0.15, (10, 10, 110, 110), 41)])
    report = app.agent.run("find the cup", blank_image)
    assert tools_used(report)[:2] == ["detect", "detect"]
    assert detector.calls == [0.25, 0.10] and len(report.descriptions) == 1


def test_open_vocabulary_fallback_goes_straight_to_vlm(blank_image):
    app, detector = make_app([])
    report = app.agent.run("find the screwdriver", blank_image)
    assert tools_used(report) == ["describe_scene", "finish"] and detector.calls == []
    assert report.scene_note


def test_nothing_found_ends_gracefully_with_scene_answer(blank_image):
    app, _ = make_app([])
    report = app.agent.run("find the cup", blank_image)
    assert tools_used(report) == ["detect", "detect", "describe_scene", "finish"]
    assert "No detector result" in report.final_summary


def test_tiled_search_only_for_large_images():
    app, detector = make_app([])
    big = np.full((1500, 2000, 3), 100, dtype=np.uint8)
    report = app.agent.run("find the cup", big)
    assert "detect_tiled" in tools_used(report)


def test_useless_caption_triggers_a_more_explicit_retry(blank_image):
    vlm = MockVLM(bad_captions=1)
    app, _ = make_app([det("cup", 0.9)], vlm)
    report = app.agent.run("find the cup and describe its color", blank_image)
    assert report.descriptions[0].valid and "plain background" in report.descriptions[0].summary
    assert "one full sentence" in vlm.prompts[1]  # the 2nd question is the explicit retry
    assert report.metrics["vlm_calls"] == 1  # a visit is counted once, however many questions it needs


def test_one_visit_asks_one_question_per_aspect_and_position_is_free(blank_image):
    vlm = MockVLM()
    app, _ = make_app([det("cup", 0.9)], vlm)
    report = app.agent.run("find the cup and describe its color, condition and position", blank_image)
    attrs = report.descriptions[0].attributes
    assert set(attrs) == {"color", "condition", "position"} and attrs["position"] == "upper left"
    assert app.profiler.counter("vlm.questions") == 3  # caption + color + condition (position not asked)


def test_vlm_verification_is_a_soft_signal_not_a_filter(blank_image):
    vlm = MockVLM(verify_answer="No.")
    app, _ = make_app([det("cup", 0.9)], vlm, vlm_verify=True)
    report = app.agent.run("find the cup", blank_image)
    assert report.descriptions[0].matches_query is False  # recorded ...
    assert "VLM disagrees with detector" in report.final_summary  # ... and flagged ...
    assert "described 1" in report.final_summary  # ... but the detection is NOT dropped


def test_verification_is_off_by_default(blank_image):
    vlm = MockVLM(verify_answer="No.")
    app, _ = make_app([det("cup", 0.9)], vlm)
    report = app.agent.run("find the cup", blank_image)
    assert report.descriptions[0].matches_query is None and not any(p.startswith("Is this a") for p in vlm.prompts)


def test_vlm_budget_is_enforced(blank_image):
    dets = [det("cup", 0.9, (10 + i * 40, 10, 50 + i * 40, 90)) for i in range(3)]
    app, _ = make_app(dets, max_vlm_calls=1, min_box_area_px=100)
    report = app.agent.run("find the cups", blank_image)
    assert report.metrics["vlm_calls"] == 1 and len(report.descriptions) == 1


def test_cache_saves_vlm_calls_across_frames(blank_image):
    app, _ = make_app([det("cup", 0.9)])
    task = app.agent.parse_goal("find the cup")
    first = app.agent.run_frame(task, blank_image, 0)
    second = app.agent.run_frame(task, blank_image, 1)
    assert first.metrics["vlm_calls"] == 1 and second.metrics["vlm_calls"] == 0
    assert second.metrics["cache_hits"] == 1 and second.descriptions[0].from_cache
    assert second.detections[0].track_id == first.detections[0].track_id  # identity persisted


def test_guard_rails_unknown_tool_and_planner_loop(blank_image):
    class Rogue(Planner):
        def next_action(self, state):
            return Action("delete_everything", {})

    app, _ = make_app([])
    app.agent.planner = Rogue()
    report = app.agent.run("find the cup", blank_image)
    assert not report.steps[0].observation.ok and "unknown tool" in report.steps[0].observation.message
    assert report.steps[-1].action.tool == "finish" and "repeated" in report.final_summary


def test_bad_tool_arguments_do_not_crash(blank_image):
    class BadArgs(Planner):
        def next_action(self, state):
            return Action("describe_object", {"index": 99}) if state.detect_attempts else Action("detect", {})

    app, _ = make_app([det("cup", 0.9)])
    app.agent.planner = BadArgs()
    report = app.agent.run("find the cup", blank_image)
    assert any("ToolError" in s.observation.message for s in report.steps)


def test_llm_planner_chooses_among_legal_actions_only(blank_image):
    vlm = MockVLM(text_replies=["1", "7"])  # 1 = valid choice, 7 = out of range -> falls back to option 0
    cfg = load_config(None, {"agent": {"planner": "llm"}})
    app = build_app(cfg, detector=MockDetector(COCO80, []), vlm=vlm)
    report = app.agent.run("find the cup", blank_image)
    assert report.steps[1].action.tool == "describe_scene" and "[llm chose 1]" in report.steps[1].action.thought
    assert vlm.text_calls >= 1 and report.steps[-1].action.tool == "finish"


def test_llm_planner_skips_model_when_only_one_option(blank_image):
    vlm = MockVLM()
    cfg = load_config(None, {"agent": {"planner": "llm"}})
    app = build_app(cfg, detector=MockDetector(COCO80, [det("cup", 0.9)]), vlm=vlm)
    app.agent.run("find the cup", blank_image)
    assert vlm.text_calls == 0


def test_video_runner_reports_savings(blank_image):
    from edgevlm.pipeline.video import run_video

    app, _ = make_app([det("cup", 0.9)])
    frames = ((i, blank_image) for i in range(5))
    result = run_video(app.agent, "find the cup", frames)
    assert result.vlm_calls == 1 and result.cache_hits == 4 and result.saved_pct == pytest.approx(80.0)
