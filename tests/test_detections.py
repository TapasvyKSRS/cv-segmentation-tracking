import numpy as np
import pytest

from src.appearance import appearance_cost, color_features
from src.matching import iou_between, without_duplicates
from src.multi_track import MultiObjectTracker

RED, BLUE, GREEN = (0, 0, 220), (220, 0, 0), (0, 200, 0)


def people(*colors_and_x):
    """An image with one 20 x 60 person per (colour, x), and the boxes."""
    frame = np.full((120, 400, 3), 60, dtype=np.uint8)
    boxes = []
    for color, x in colors_and_x:
        frame[30:90, x - 10:x + 10] = color
        boxes.append([x, 60, 20, 60])
    return frame, np.array(boxes, dtype=float)


def test_iou():
    a = np.array([[10, 10, 20, 20.0]])
    b = np.array([[10, 10, 20, 20.0], [20, 10, 20, 20], [100, 10, 20, 20]])
    assert iou_between(a, b)[0] == pytest.approx([1, 1 / 3, 0])


def test_of_two_overlapping_boxes_the_better_one_stays():
    boxes = np.array([[50, 60, 20, 60.0], [52, 60, 20, 60], [90, 60, 20, 60]])
    assert without_duplicates(boxes, np.array([40, 90, 10]), 0.4).tolist() == [1, 2]
    assert without_duplicates(np.zeros((0, 4)), np.zeros(0), 0.4).tolist() == []


def test_colors_tell_people_apart():
    features = color_features(*people((RED, 50), (BLUE, 150), (RED, 250)))
    cost = appearance_cost(features, features)
    assert cost[0, 2] < 0.1
    assert cost[0, 1] > 0.9


def test_box_outside_the_image_does_not_crash():
    frame, _ = people((RED, 50))
    assert not color_features(frame, np.array([[-500, 60, 20, 60.0]])).any()


def test_unsure_boxes_continue_a_track_but_do_not_start_one():
    tracker = MultiObjectTracker(new_track_score=20)
    boxes = np.array([[50, 60, 20, 60.0]])
    for _ in range(5):
        assert tracker.update(boxes, np.array([10.0])) == []
    for _ in range(3):
        tracks = tracker.update(boxes, np.array([80.0]))
    assert len(tracks) == 1
    assert tracker.update(boxes, np.array([10.0]))[0].state == "tracked"


def test_clothes_decide_when_positions_do_not():
    """Two people stand side by side, and swap places while hidden."""
    for weight, keeps_clothes in ((0.0, False), (1.0, True)):
        tracker = MultiObjectTracker(appearance_weight=weight, handle_merges=False)
        for _ in range(10):
            frame, boxes = people((RED, 100), (GREEN, 122))
            tracks = tracker.update(boxes, None, color_features(frame, boxes))
        red_id = min(tracks, key=lambda t: t.box[0]).id
        for _ in range(3):
            tracker.update(np.zeros((0, 4)), None, np.zeros((0, 256)))
        frame, boxes = people((GREEN, 100), (RED, 122))
        tracks = tracker.update(boxes, None, color_features(frame, boxes))
        assert (max(tracks, key=lambda t: t.box[0]).id == red_id) == keeps_clothes


def test_detector_keeps_only_people():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.detector import PersonDetector

    class FakeModel(torch.nn.Module):
        def forward(self, images):
            assert images[0].shape == (3, 120, 400)
            return [{
                "boxes": torch.tensor([[10.0, 20, 30, 80]] * 3),
                "labels": torch.tensor([1, 3, 1]),  # person, car, person
                "scores": torch.tensor([0.9, 0.9, 0.01]),
            }]

    result = PersonDetector(FakeModel(), device="cpu")(people((RED, 50))[0])
    assert len(result) == 1
    assert result[0][1:] == pytest.approx((10, 20, 20, 60, 90))
