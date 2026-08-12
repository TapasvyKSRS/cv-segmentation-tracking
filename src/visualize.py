from __future__ import annotations

import cv2
import numpy as np


def overlay_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.35,
) -> np.ndarray:
    vis = frame.copy()
    overlay = frame.copy()
    overlay[mask > 0] = (0, 255, 0)
    return cv2.addWeighted(overlay, alpha, vis, 1.0 - alpha, 0)


def draw_tracking(
    frame: np.ndarray,
    centroid: tuple[int, int] | None,
    bbox: tuple[int, int, int, int] | None,
    path: list[tuple[int, int]],
) -> np.ndarray:
    vis = frame.copy()

    if bbox is not None:
        x, y, w, h = bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 255, 0), 2)

    if centroid is not None:
        cv2.circle(vis, centroid, 5, (0, 0, 255), -1)

    if len(path) >= 2:
        pts = np.array(path, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=False, color=(0, 0, 255), thickness=2)

    return vis
