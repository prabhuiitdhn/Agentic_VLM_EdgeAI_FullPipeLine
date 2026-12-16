import numpy as np

from conftest import det
from edgevlm.agent.memory import ObjectMemory, crop_signature
from edgevlm.agent.policy import TopKAreaPolicy
from edgevlm.agent.tracker import IouTracker
from edgevlm.core.config import CacheConfig
from edgevlm.core.types import ObjectDescription


def _solid(bgr, size=64):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = bgr
    return img


def _desc(valid=True):
    return ObjectDescription(det("cup", 0.9), "a cup", valid=valid)


def test_signature_separates_colours_that_dhash_alone_cannot():
    red, blue = crop_signature(_solid((0, 0, 255))), crop_signature(_solid((255, 0, 0)))
    assert red.hash == blue.hash  # both flat -> identical gradients
    assert not red.close_to(blue, 6)
    assert red.close_to(crop_signature(_solid((10, 10, 245))), 6)


def test_memory_hit_miss_refresh_and_invalid():
    mem = ObjectMemory(CacheConfig(refresh_every_n_frames=10))
    sig = crop_signature(_solid((0, 0, 255)))
    assert mem.lookup(det("cup", 0.9), sig, "k", 0) is None
    mem.store(sig, "k", 0, _desc())
    hit = mem.lookup(det("cup", 0.8), sig, "k", 5)
    assert hit is not None and hit.from_cache and hit.detection.score == 0.8
    assert mem.lookup(det("cup", 0.9), sig, "other-prompt", 5) is None
    assert mem.lookup(det("cup", 0.9), sig, "k", 10) is None  # stale -> re-describe
    mem.store(crop_signature(_solid((0, 255, 0))), "k", 0, _desc(valid=False))
    assert mem.lookup(det("cup", 0.9), crop_signature(_solid((0, 255, 0))), "k", 1) is None


def test_memory_lru_eviction():
    mem = ObjectMemory(CacheConfig(max_entries=2))
    sigs = [crop_signature(_solid(c)) for c in [(0, 0, 255), (0, 255, 0), (255, 0, 0)]]
    for s in sigs:
        mem.store(s, "k", 0, _desc())
    assert mem.lookup(det("cup", 0.9), sigs[0], "k", 0) is None  # oldest evicted
    assert mem.lookup(det("cup", 0.9), sigs[2], "k", 0) is not None


def test_tracker_keeps_identity_and_separates_labels():
    tr = IouTracker()
    a = tr.update([det("cup", 0.9, (0, 0, 100, 100))], 0)[0].track_id
    b = tr.update([det("cup", 0.9, (5, 5, 105, 105))], 1)[0].track_id
    c = tr.update([det("bottle", 0.9, (5, 5, 105, 105))], 2)[0].track_id
    assert a == b and c != a


def test_tracker_expires_old_tracks():
    tr = IouTracker(max_age=2)
    a = tr.update([det("cup", 0.9)], 0)[0].track_id
    assert tr.update([det("cup", 0.9)], 10)[0].track_id != a


def test_policy_filters_small_and_ranks_by_confidence_times_size():
    policy = TopKAreaPolicy(k=2, min_area_px=400)
    dets = [
        det("a", 0.9, (0, 0, 10, 10)),  # too small
        det("b", 0.9, (0, 0, 100, 100)),
        det("c", 0.5, (0, 0, 200, 200)),
        det("d", 0.4, (0, 0, 50, 50)),
    ]
    picked = policy.select(dets, (240, 320, 3))
    assert [d.label for d in picked] == ["c", "b"]
