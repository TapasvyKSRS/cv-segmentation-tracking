import numpy as np
import pytest

from src.kalman import BoxKalmanFilter
from src.matching import distance_cost, greedy_match, hungarian_match
from src.multi_track import MultiObjectTracker


def run(tracker, *frames):
    """Each frame is a list of [cx, cy, w, h] boxes."""
    for boxes in frames:
        tracks = tracker.update(np.array(boxes, dtype=float).reshape(-1, 4))
    return tracks


def test_kalman_learns_the_speed():
    kalman = BoxKalmanFilter([0, 50, 20, 60])
    for i in range(1, 30):
        kalman.predict()
        kalman.update([4 * i, 50, 20, 60])
    assert kalman.x[4] == pytest.approx(4, abs=0.1)
    assert kalman.predict()[0] == pytest.approx(4 * 30, abs=0.5)


def test_kalman_uncertainty_grows_and_shrinks():
    kalman = BoxKalmanFilter([0, 0, 20, 60])
    start = kalman.P[0, 0]
    kalman.predict()
    grown = kalman.P[0, 0]
    kalman.update([0, 0, 20, 60])
    assert grown > start
    assert kalman.P[0, 0] < grown


def test_hungarian_finds_a_pair_that_greedy_misses():
    # Greedy takes the cheapest pair (0, 0). Then track 1 has nothing left.
    cost = np.array([[0.1, 0.2], [0.3, 0.9]])
    assert greedy_match(cost, 0.6) == [(0, 0)]
    assert sorted(hungarian_match(cost, 0.6)) == [(0, 1), (1, 0)]


def test_no_match_over_the_limit():
    far = distance_cost(np.array([[0, 0, 20, 60.0]]), np.array([[300, 0, 20, 60.0]]))
    assert hungarian_match(far, 0.6) == []


def test_noise_gets_no_id():
    tracker = MultiObjectTracker(min_hits=3)
    assert run(tracker, [[50, 50, 20, 60]], [], [[200, 50, 20, 60]], []) == []
    assert tracker.ids_given == 0


def test_ids_survive_when_two_people_merge_and_pass():
    tracker = MultiObjectTracker()
    start = end = None
    for i in range(80):
        a, b = 50 + 3 * i, 290 - 3 * i  # They meet at frame 40.
        if abs(a - b) > 22:
            boxes = [[a, 100, 20, 60], [b, 104, 20, 60]]
        else:  # One blob around both of them.
            boxes = [[(a + b) / 2, 102, abs(a - b) + 20, 64]]
        tracks = run(tracker, boxes)
        if i == 10:
            start = {t.id: t.box[0] for t in tracks}
    end = {t.id: t.box[0] for t in tracks}

    assert tracker.ids_given == 2
    left = min(start, key=start.get)
    right = max(start, key=start.get)
    assert end[left] > end[right]  # They passed each other and kept their IDs.


def test_id_survives_a_short_occlusion_but_not_a_long_one():
    walk = [[[50 + 4 * i, 100, 20, 60]] for i in range(60)]
    tracker = MultiObjectTracker(max_missed=20)
    run(tracker, *walk[:20], *[[]] * 10, *walk[30:35])
    assert tracker.ids_given == 1

    tracker = MultiObjectTracker(max_missed=5)
    run(tracker, *walk[:20], *[[]] * 10, *walk[30:35])
    assert tracker.ids_given == 2
