"""Single-object tracking on segmentation masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Point = tuple[float, float]


@dataclass
class TrackResult:
    """
    What the tracker knows after one frame.

    status is one of:
      "tracked"    the target was found in this frame
      "predicted"  not found, `predicted` is where it should be
      "lost"       there is no active target
    """

    status: str = "lost"
    track_id: int | None = None
    centroid: Point | None = None
    predicted: Point | None = None
    bbox: tuple[int, int, int, int] | None = None
    area: float = 0.0
    contour: np.ndarray | None = None


def mask_centroid(mask: np.ndarray) -> Point | None:
    """Centre of mass of a mask (or contour), or None if it is empty."""
    m = cv2.moments(mask)
    if m["m00"] == 0:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


class CentroidTracker:
    """
    Follows one object with a constant-velocity prediction.

    1. Find all blobs in the mask that are large enough.
    2. Predict where the target should be now.
    3. Take the blob closest to the prediction, if it is close enough.
    4. Otherwise keep predicting. After `max_missed` frames, give up and start
       a new track, with a new track_id, on the largest blob.
    """

    def __init__(
        self,
        min_area: float = 250.0,
        max_history: int = 100,
        max_jump: float = 40.0,
        max_missed: int = 10,
        smoothing: float = 0.7,
    ) -> None:
        self.min_area = min_area
        self.max_history = max_history
        self.max_jump = max_jump
        self.max_missed = max_missed
        self.smoothing = smoothing

        self.track_id = 0
        self._reset()

    def _reset(self) -> None:
        self.path: list[Point] = []
        self.last_centroid: np.ndarray | None = None
        self.velocity = np.zeros(2)
        self.missed_frames = 0

    def _find_candidates(self, mask: np.ndarray) -> list[TrackResult]:
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            centroid = mask_centroid(contour)
            if area < self.min_area or centroid is None:
                continue
            candidates.append(
                TrackResult(
                    status="tracked",
                    centroid=centroid,
                    bbox=cv2.boundingRect(contour),
                    area=area,
                    contour=contour,
                )
            )
        return candidates

    def update(self, mask: np.ndarray) -> TrackResult:
        candidates = self._find_candidates(mask)

        if self.last_centroid is not None:
            # After missed frames the target has moved several steps, so the
            # prediction has to move on as well.
            steps = self.missed_frames + 1
            predicted = self.last_centroid + self.velocity * steps

            if candidates:
                nearest = min(
                    candidates,
                    key=lambda c: np.linalg.norm(np.array(c.centroid) - predicted),
                )
                distance = np.linalg.norm(np.array(nearest.centroid) - predicted)
                if distance <= self.max_jump:
                    return self._accept(nearest, steps)

            self.missed_frames += 1
            if self.missed_frames <= self.max_missed:
                return TrackResult(
                    status="predicted",
                    track_id=self.track_id,
                    predicted=(float(predicted[0]), float(predicted[1])),
                )
            self._reset()

        if not candidates:
            return TrackResult()

        self.track_id += 1
        return self._accept(max(candidates, key=lambda c: c.area), steps=1)

    def _accept(self, found: TrackResult, steps: int) -> TrackResult:
        centroid = np.array(found.centroid)

        if self.last_centroid is not None:
            measured = (centroid - self.last_centroid) / steps
            # Smoothing keeps one noisy frame from changing the velocity a lot.
            self.velocity = (
                self.smoothing * self.velocity + (1 - self.smoothing) * measured
            )

        self.last_centroid = centroid
        self.missed_frames = 0
        self.path = (self.path + [found.centroid])[-self.max_history:]

        found.track_id = self.track_id
        return found
