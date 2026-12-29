"""Describe what a person looks like by the colours of the clothes."""

from __future__ import annotations

import cv2
import numpy as np

BINS = [8, 4, 4]  # Hue, saturation, brightness.


def color_features(frame_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """
    One row per box: a colour histogram of the upper body, then of the legs.

    Only the middle of the box is used, because its edges show background.
    boxes: (N, 4) array of [cx, cy, w, h].
    """
    height, width = frame_bgr.shape[:2]
    features = np.zeros((len(boxes), 2 * int(np.prod(BINS))), dtype=np.float32)

    for row, (cx, cy, w, h) in zip(features, boxes):
        x1, x2 = np.clip([cx - 0.3 * w, cx + 0.3 * w], 0, width).astype(int)
        parts = []
        for top, bottom in ((-0.35, 0.0), (0.0, 0.4)):
            y1, y2 = np.clip([cy + top * h, cy + bottom * h], 0, height).astype(int)
            hist = np.zeros(BINS, dtype=np.float32)
            if x2 > x1 and y2 > y1:
                hsv = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist(
                    [hsv], [0, 1, 2], None, BINS, [0, 180, 0, 256, 0, 256]
                )
            parts.append(hist.ravel() / max(hist.sum(), 1.0))
        row[:] = np.concatenate(parts) / 2  # The whole row adds up to 1.
    return features


def appearance_cost(tracks: np.ndarray, detections: np.ndarray) -> np.ndarray:
    """0 for the same colours, 1 for no colour in common (Hellinger distance)."""
    similarity = np.sqrt(tracks) @ np.sqrt(detections).T
    return np.sqrt(np.clip(1.0 - similarity, 0.0, 1.0))
