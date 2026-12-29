import numpy as np
import pytest

from src.crowd_data import generate_crowd
from src.kalman import BoxKalmanFilter
from src.live import simulate_live
from src.mot_metrics import evaluate_tracks
from src.multi_pipeline import DETECTORS
from src.multi_track import MultiObjectTracker
from src.online import OnlineTracker


def test_one_long_step_equals_many_short_ones():
    a, b = BoxKalmanFilter([0, 50, 20, 60]), BoxKalmanFilter([0, 50, 20, 60])
    a.x[4:] = b.x[4:] = [4, 1]
    a.predict(3)
    for _ in range(3):
        b.predict()
    assert a.box == pytest.approx(b.box)
    assert a.speed == pytest.approx([4, 1])


def test_ids_survive_skipped_frames():
    """Only every 6th frame is seen, and the person moves 48 px in between."""
    tracker = MultiObjectTracker(handle_merges=False)
    for i in range(0, 60, 6):
        tracks = tracker.update(np.array([[8 * i, 100, 20, 60.0]]), frames=6)
        if i < 30:  # Give the filter some time to learn the speed.
            tracker.max_cost = 1.5
        else:
            tracker.max_cost = 0.3
    assert tracker.ids_given == 1
    assert tracks[0].box_speed[0] == pytest.approx(8, abs=0.5)


def test_moving_boxes_on_helps_a_slow_detector(tmp_path):
    truth = generate_crowd(tmp_path / "crowd.avi", tmp_path / "gt.txt")
    detections = {
        frame: [box._replace(flag=100) for box in boxes if box.flag]
        for frame, boxes in truth.items()
    }

    def run(fps, compensate=True):
        result, used = simulate_live(
            tmp_path / "crowd.avi", detections, DETECTORS["rcnn"], fps, 20, compensate
        )
        return evaluate_tracks(truth, result)["hota"], used

    instant, all_frames = run(1e9)
    slow, some_frames = run(8)
    slow_plain, _ = run(8, compensate=False)
    assert all_frames == 300
    assert some_frames == pytest.approx(300 * 8 / 20, abs=2)
    assert instant > slow > slow_plain + 0.1


def test_online_tracker():
    online = OnlineTracker("mog2", frame_time=0.1)
    background = np.full((200, 400, 3), 90, dtype=np.uint8)
    for i in range(20):
        assert online.step(background, i * 0.1) == []
    for i in range(20):
        frame = background.copy()
        frame[60:120, 50 + 5 * i:75 + 5 * i] = 250
        tracks = online.step(frame, 2.0 + i * 0.1)
    assert len(tracks) == 1
    now = online.box_after(tracks[0], 0.0)
    later = online.box_after(tracks[0], 0.2)
    assert later[0] - now[0] == pytest.approx(10, abs=2)

    online.step(background, 0.0)  # The video starts again.
    assert online.tracker.ids_given == 0
