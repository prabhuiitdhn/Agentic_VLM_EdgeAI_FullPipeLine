from types import SimpleNamespace as NS

import numpy as np

from mamoe import adapters
from mamoe.blackboard import Region
from mamoe.evaluation import Item, apply_detector


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image, conf_threshold=0.25, classes=None):
        return [NS(label=l, score=s, bbox=NS(x1=b[0], y1=b[1], x2=b[2], y2=b[3])) for l, s, b in self.boxes]


def item(name, bbox, kind="real"):
    return Item(name, np.zeros((200, 200, 3), np.uint8), Region(1, "car", bbox), {"red"}, kind)


def test_detector_box_replaces_the_ground_truth_box_and_a_miss_is_recorded(monkeypatch):
    monkeypatch.setattr(adapters, "load_detector", lambda threads=0: FakeDetector([("truck", 0.8, (22, 22, 98, 98))]))
    found, missed, synth = item("found", (20, 20, 100, 100)), item("missed", (120, 120, 190, 190)), item("syn", (0, 0, 9, 9), "synthetic")
    stats = apply_detector([found, missed, synth])
    assert found.detected and found.region.label == "truck" and found.region.bbox == (22, 22, 98, 98)
    assert found.det_info["iou"] > 0.8
    assert not missed.detected and missed.region.bbox == (120, 120, 190, 190)
    assert synth.detected and synth.region.bbox == (0, 0, 9, 9)  # synthetic squares keep their own box
    assert stats["detector_recall"] == 0.5 and stats["missed"] == ["missed"]


def test_a_detection_with_low_overlap_does_not_count_as_finding_the_object(monkeypatch):
    monkeypatch.setattr(adapters, "load_detector", lambda threads=0: FakeDetector([("car", 0.9, (60, 60, 200, 200))]))
    it = item("shifted", (20, 20, 100, 100))
    apply_detector([it])
    assert not it.detected
