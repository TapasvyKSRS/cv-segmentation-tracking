import cv2
import numpy as np
import pytest

from src.optical_flow import OpticalFlowTracker


def scene(x):
    """A textured patch at column x, and its mask."""
    texture = np.random.default_rng(0).integers(0, 255, (10, 10, 3), np.uint8)
    patch = cv2.resize(texture, (50, 50), interpolation=cv2.INTER_CUBIC)
    frame = np.full((120, 300, 3), 40, dtype=np.uint8)
    mask = np.zeros((120, 300), dtype=np.uint8)
    frame[30:80, x:x + 50] = patch
    mask[30:80, x:x + 50] = 255
    return frame, mask


def test_follows_known_motion():
    tracker = OpticalFlowTracker()
    start = tracker.update(*scene(40), track_id=1)
    for x in range(43, 71, 3):
        end = tracker.update(*scene(x), track_id=1)
    assert end[0] - start[0] == pytest.approx(30, abs=1)
    assert end[1] - start[1] == pytest.approx(0, abs=1)


def test_no_answer_while_hidden_and_restart_on_new_target():
    tracker = OpticalFlowTracker()
    frame, mask = scene(40)
    tracker.update(frame, mask, track_id=1)
    assert tracker.update(frame, np.zeros_like(mask), track_id=1) is None

    frame, mask = scene(200)
    x, _ = tracker.update(frame, mask, track_id=2)
    assert x == pytest.approx(224.5, abs=1)
    assert len(tracker.path) == 1
