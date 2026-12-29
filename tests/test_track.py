import cv2
import numpy as np
import pytest

from src.track import CentroidTracker


def blobs(*boxes):
    mask = np.zeros((200, 400), dtype=np.uint8)
    for x, y, size in boxes:
        cv2.rectangle(mask, (x, y), (x + size, y + size), 255, -1)
    return mask


def test_empty_mask_is_lost():
    assert CentroidTracker().update(blobs()).status == "lost"


def test_keeps_target_when_a_larger_object_appears():
    tracker = CentroidTracker()
    first = tracker.update(blobs((50, 50, 20)))
    second = tracker.update(blobs((55, 50, 20), (300, 50, 60)))
    assert second.track_id == first.track_id
    assert second.centroid[0] == pytest.approx(65, abs=1)


def test_prediction_moves_on_while_the_target_is_hidden():
    tracker = CentroidTracker()
    for i in range(20):
        tracker.update(blobs((20 + 8 * i, 50, 20)))
    hidden = [tracker.update(blobs()) for _ in range(6)]
    assert all(r.status == "predicted" for r in hidden)
    xs = [r.predicted[0] for r in hidden]
    assert np.diff(xs) == pytest.approx([8] * 5, abs=0.5)

    # It comes back 7 steps later, where the prediction expects it.
    back = tracker.update(blobs((20 + 8 * 26, 50, 20)))
    assert (back.status, back.track_id) == ("tracked", 1)


def test_new_id_after_the_target_is_gone_for_long():
    tracker = CentroidTracker(max_missed=3)
    tracker.update(blobs((50, 50, 20)))
    for _ in range(3):
        assert tracker.update(blobs((300, 50, 20))).status == "predicted"
    result = tracker.update(blobs((300, 50, 20)))
    assert (result.status, result.track_id) == ("tracked", 2)
    assert len(tracker.path) == 1  # The old path is not connected.
