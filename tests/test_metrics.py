import numpy as np

from src.metrics import centroid_error, dice_score, iou_score


def test_identical_masks():
    a = np.zeros((10, 10), dtype=np.uint8)
    a[2:6, 3:7] = 255
    assert iou_score(a, a) == 1.0
    assert dice_score(a, a) == 1.0


def test_disjoint_masks():
    a = np.zeros((10, 10), dtype=np.uint8)
    b = np.zeros((10, 10), dtype=np.uint8)
    a[1:3, 1:3] = 255
    b[7:9, 7:9] = 255
    assert iou_score(a, b) == 0.0
    assert dice_score(a, b) == 0.0


def test_centroid_error():
    assert centroid_error((0, 0), (3, 4)) == 5.0
