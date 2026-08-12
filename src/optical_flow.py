from __future__ import annotations

import cv2
import numpy as np


class OpticalFlowTracker:
    """
    Sparse Lucas-Kanade optical-flow tracker.

    Features are initialized inside the segmented object mask.
    Their motion is then estimated between consecutive video frames.
    The mean position of the successfully tracked feature points is used
    as the optical-flow object centroid.
    """

    def __init__(
        self,
        max_corners: int = 50,
        quality_level: float = 0.01,
        min_distance: int = 7,
        max_history: int = 100,
        max_path_jump: float = 80.0,
    ) -> None:

        self.feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=7,
        )

        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                10,
                0.03,
            ),
        )

        self.max_history = max_history
        self.max_path_jump = max_path_jump

        self.prev_gray: np.ndarray | None = None
        self.prev_points: np.ndarray | None = None
        self.current_points: np.ndarray | None = None

        self.tracked_centroid: np.ndarray | None = None

        self.path: list[tuple[int, int]] = []

    def initialize(
        self,
        frame_bgr: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[int, int] | None:

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        points = cv2.goodFeaturesToTrack(
            gray,
            mask=mask,
            **self.feature_params,
        )

        self.prev_gray = gray
        self.prev_points = points
        self.current_points = points

        if points is None or len(points) == 0:
            return None

        moments = cv2.moments(mask)

        if moments["m00"] == 0:
            return None

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        self.tracked_centroid = np.array(
            [cx, cy],
            dtype=np.float32,
        )

        centroid = (
            int(round(cx)),
            int(round(cy)),
        )

        self._append_path_point(centroid)

        return centroid

    def update(
        self,
        frame_bgr: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[int, int] | None:

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None or self.prev_points is None:
            if mask is None:
                return None

            return self.initialize(frame_bgr, mask)

        new_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.prev_points,
            None,
            **self.lk_params,
        )

        if new_points is None or status is None:
            self.prev_gray = gray
            self.prev_points = None
            return None

        valid_status = status.flatten() == 1

        good_new = new_points[valid_status].reshape(-1, 2)
        good_old = self.prev_points[valid_status].reshape(-1, 2)

        if len(good_new) == 0:
            self.prev_gray = gray
            self.prev_points = None
            return None


        # Keep only points that still belong to the tracked object.
        if mask is not None:
            keep_indices = []

            height, width = mask.shape[:2]

            for i, point in enumerate(good_new):
                x, y = point

                x_int = int(round(x))
                y_int = int(round(y))

                if (
                    0 <= x_int < width
                    and 0 <= y_int < height
                    and mask[y_int, x_int] > 0
                ):
                    keep_indices.append(i)

            if len(keep_indices) == 0:
                self.prev_gray = gray
                self.prev_points = None

                return self.initialize(
                    frame_bgr,
                    mask,
                )

            good_new = good_new[keep_indices]
            good_old = good_old[keep_indices]


        # Calculate how far the tracked visual features moved.
        displacements = good_new - good_old

        # Median is more robust than the mean if one feature drifts.
        motion = np.median(
            displacements,
            axis=0,
        )


        # Move the object centroid by the estimated optical-flow motion.
        if self.tracked_centroid is None:
            if mask is None:
                return None

            moments = cv2.moments(mask)

            if moments["m00"] == 0:
                return None

            self.tracked_centroid = np.array(
                [
                    moments["m10"] / moments["m00"],
                    moments["m01"] / moments["m00"],
                ],
                dtype=np.float32,
            )
        else:
            self.tracked_centroid += motion


        centroid = (
            int(round(self.tracked_centroid[0])),
            int(round(self.tracked_centroid[1])),
        )


        good_new = good_new.reshape(-1, 1, 2)

        self.prev_gray = gray
        self.prev_points = good_new
        self.current_points = good_new

        self._append_path_point(centroid)

        return centroid

    def _append_path_point(
        self,
        centroid: tuple[int, int],
    ) -> None:

        # If the new point is unrealistically far from the previous one,
        # treat it as a new track instead of drawing a long connecting line.
        if self.path:
            previous = np.array(
                self.path[-1],
                dtype=np.float32,
            )

            current = np.array(
                centroid,
                dtype=np.float32,
            )

            jump_distance = np.linalg.norm(
                current - previous
            )

            if jump_distance > self.max_path_jump:
                self.path = []

        self.path.append(centroid)

        # Keep only recent trajectory history.
        if len(self.path) > self.max_history:
            self.path = self.path[-self.max_history:]

    @staticmethod
    def _centroid(
        points: np.ndarray,
    ) -> tuple[int, int] | None:

        if points is None or len(points) == 0:
            return None

        pts = points.reshape(-1, 2)

        cx = int(np.mean(pts[:, 0]))
        cy = int(np.mean(pts[:, 1]))

        return cx, cy


        #segmentation mask
              #↓
        #find interesting image points
              #↓
        #Lucas–Kanade optical flow
              #↓
        #follow those points frame-to-frame
              #↓
        #average point position
              #↓
        #optical-flow centroid