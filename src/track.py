from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class TrackResult:
    centroid: Optional[tuple[int, int]]
    bbox: Optional[tuple[int, int, int, int]]
    area: float


class CentroidTracker:
    """
    Lightweight single-object tracker.

    The largest segmented foreground contour is treated as the target object.
    Its contour moments provide a frame-wise centroid.
    """

    def __init__(
        self,
        min_area: float = 250.0,
        max_history: int = 100,
        max_jump: float = 80.0,
        max_missed: int = 10,
    ):
        self.min_area = min_area
        self.max_history = max_history
        self.max_jump = max_jump
        self.max_missed = max_missed

        self.path: list[tuple[int, int]] = []

        self.last_centroid: tuple[int, int] | None = None
        self.missed_frames = 0
        self.velocity = np.array([0.0, 0.0], dtype=np.float32)

    def update(self, mask: np.ndarray) -> TrackResult:
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates = []

        # Build a list of valid foreground objects.
        for contour in contours:
            area = float(cv2.contourArea(contour))

            if area < self.min_area:
                continue

            moments = cv2.moments(contour)

            if moments["m00"] == 0:
                continue

            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            centroid = (cx, cy)
            bbox = cv2.boundingRect(contour)

            candidates.append(
                {
                    "centroid": centroid,
                    "bbox": bbox,
                    "area": area,
                }
            )

        # No valid foreground object was found.
        if not candidates:
            self.missed_frames += 1

            if self.missed_frames > self.max_missed:
                self.last_centroid = None
                self.velocity = np.array(
                    [0.0, 0.0],
                    dtype=np.float32,
                )
                self.path = []

            return TrackResult(None, None, 0.0)

        # First detection: initialize with the largest object.
        if self.last_centroid is None:
            selected = max(
                candidates,
                key=lambda item: item["area"],
            )

        else:
            last_x, last_y = self.last_centroid

            # Predict where the tracked object should appear
            # in the current frame using its estimated velocity.
            predicted_position = (
                np.array([last_x, last_y], dtype=np.float32)
                + self.velocity
            )

            predicted_x = predicted_position[0]
            predicted_y = predicted_position[1]

            # Choose the detection closest to the predicted position,
            # rather than simply closest to the previous position.
            selected = min(
                candidates,
                key=lambda item: np.hypot(
                    item["centroid"][0] - predicted_x,
                    item["centroid"][1] - predicted_y,
                ),
            )

            distance = np.hypot(
                selected["centroid"][0] - predicted_x,
                selected["centroid"][1] - predicted_y,
            )

            # Reject unrealistic jumps to another object.
            if distance > self.max_jump:
                self.missed_frames += 1

                if self.missed_frames <= self.max_missed:
                    return TrackResult(None, None, 0.0)

                # Target was lost for several frames:
                # start a new track using the largest current object.
                selected = max(
                    candidates,
                    key=lambda item: item["area"],
                )

                # Do not connect the old object's trajectory
                # to a newly acquired object.
                self.path = []

        centroid = selected["centroid"]
        bbox = selected["bbox"]
        area = selected["area"]

        # Estimate object velocity from the change in centroid position.
        if self.last_centroid is not None:
            measured_velocity = np.array(
                [
                    centroid[0] - self.last_centroid[0],
                    centroid[1] - self.last_centroid[1],
                ],
                dtype=np.float32,
            )

            # Smooth the velocity estimate to reduce jitter.
            self.velocity = (
                0.7 * self.velocity
                + 0.3 * measured_velocity
            )
        else:
            self.velocity = np.array(
                [0.0, 0.0],
                dtype=np.float32,
            )

        self.last_centroid = centroid
        self.missed_frames = 0

        self.path.append(centroid)

        if len(self.path) > self.max_history:
            self.path = self.path[-self.max_history:]

        return TrackResult(
            centroid=centroid,
            bbox=bbox,
            area=area,
        )