"""Sparse Lucas-Kanade optical flow on one target."""

from __future__ import annotations

import cv2
import numpy as np

from src.track import Point, mask_centroid


class OpticalFlowTracker:
    """
    Moves a centroid along with visual feature points on the target.

    The centroid is read from the mask once, when a track starts. After that,
    only the median motion of the feature points moves it. Small errors can
    therefore add up over time (drift).

    The mask decides which points belong to the target, so this method still
    depends on the segmentation. It is not a fully independent tracker.
    """

    def __init__(
        self,
        max_corners: int = 50,
        min_points: int = 8,
        quality_level: float = 0.01,
        min_distance: int = 7,
        max_history: int = 100,
    ) -> None:
        self.min_points = min_points
        self.max_history = max_history
        self.feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=7,
        )
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )
        self.track_id: int | None = None
        self._reset()

    def _reset(self) -> None:
        self.prev_gray: np.ndarray | None = None
        self.points: np.ndarray | None = None  # Shape (N, 2), or None.
        self.centroid: np.ndarray | None = None
        self.path: list[Point] = []

    def update(
        self,
        frame_bgr: np.ndarray,
        target_mask: np.ndarray,
        track_id: int | None,
    ) -> Point | None:
        """Return the new centroid, or None if the target is not visible."""
        if track_id != self.track_id:
            self._reset()  # A different target: forget the old one.
            self.track_id = track_id

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if cv2.countNonZero(target_mask) == 0:
            self.points = None
            return None

        motion = self._follow_points(gray, target_mask)

        if motion is None or self.centroid is None:
            # New track, or all points were lost: start again from the mask.
            self.centroid = np.array(mask_centroid(target_mask))
            self.points = None
        else:
            self.centroid = self.centroid + motion

        self._refill_points(gray, target_mask)
        self.prev_gray = gray

        result = (float(self.centroid[0]), float(self.centroid[1]))
        self.path = (self.path + [result])[-self.max_history:]
        return result

    def _follow_points(
        self, gray: np.ndarray, target_mask: np.ndarray
    ) -> np.ndarray | None:
        """Follow the points into this frame and return their median motion."""
        if self.points is None or self.prev_gray is None:
            return None

        old = self.points.astype(np.float32).reshape(-1, 1, 2)
        new, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, old, None, **self.lk_params
        )
        if new is None or status is None:
            return None

        old = old.reshape(-1, 2)
        new = new.reshape(-1, 2)

        # Keep points that were found again and are still on the target.
        height, width = target_mask.shape[:2]
        xy = np.rint(new).astype(int)
        inside = (
            (xy[:, 0] >= 0) & (xy[:, 0] < width)
            & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        )
        keep = (status.ravel() == 1) & inside
        keep[keep] = target_mask[xy[keep, 1], xy[keep, 0]] > 0

        if not keep.any():
            return None

        self.points = new[keep]
        # One drifting point changes a mean, but hardly changes a median.
        return np.median(new[keep] - old[keep], axis=0)

    def _refill_points(self, gray: np.ndarray, target_mask: np.ndarray) -> None:
        """Detect new points when too few are left. The centroid stays."""
        if self.points is not None and len(self.points) >= self.min_points:
            return
        found = cv2.goodFeaturesToTrack(
            gray, mask=target_mask, **self.feature_params
        )
        if found is not None:
            self.points = found.reshape(-1, 2)
