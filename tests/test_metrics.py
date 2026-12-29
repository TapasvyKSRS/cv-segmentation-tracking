import numpy as np
import pytest

from src.metrics import centroid_error, dice_score, iou_score, success_rate


def square(x1, x2):
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:6, x1:x2] = 255
    return mask


def test_identical_masks():
    assert iou_score(square(3, 7), square(3, 7)) == 1.0
    assert dice_score(square(3, 7), square(3, 7)) == 1.0


def test_disjoint_masks():
    assert iou_score(square(0, 3), square(5, 8)) == 0.0
    assert dice_score(square(0, 3), square(5, 8)) == 0.0


def test_half_overlap():
    # 2 columns shared, 6 columns covered in total.
    assert iou_score(square(0, 4), square(2, 6)) == pytest.approx(2 / 6)
    assert dice_score(square(0, 4), square(2, 6)) == pytest.approx(4 / 8)


def test_centroid_error():
    assert centroid_error((0, 0), (3, 4)) == 5.0
    assert centroid_error(None, (3, 4)) is None


def test_success_rate_counts_missing_answers_as_failures():
    errors = [1.0, None, 50.0, 2.0, None]
    visible = [True, True, True, True, False]
    assert success_rate(errors, visible) == 0.5
    assert success_rate([], []) is None
