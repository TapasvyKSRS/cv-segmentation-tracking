import numpy as np

from src.segment import MOG2Segmenter, labels_to_mask


def test_first_frame_is_not_one_big_object():
    frame = np.full((60, 80, 3), 90, dtype=np.uint8)
    assert not MOG2Segmenter()(frame).any()


def test_moving_object_is_found():
    segmenter = MOG2Segmenter()
    background = np.full((60, 80, 3), 90, dtype=np.uint8)
    for _ in range(20):
        segmenter(background)
    frame = background.copy()
    frame[20:40, 30:50] = 250
    mask = segmenter(frame)
    assert mask[30, 40] == 255
    assert mask[5, 5] == 0


def test_network_labels_are_scaled_to_the_frame():
    labels = np.zeros((52, 70), dtype=np.uint8)
    labels[:, 35:] = 15
    mask = labels_to_mask(labels, (576, 768, 3))
    assert mask.shape == (576, 768)
    assert set(np.unique(mask)) == {0, 255}
    assert not labels_to_mask(labels, (576, 768, 3), class_ids={3}).any()
