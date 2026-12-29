"""A Kalman filter for one box that moves at roughly constant speed."""

from __future__ import annotations

import numpy as np


class BoxKalmanFilter:
    """
    State: [cx, cy, w, h, vx, vy]
    (box centre, box size, and speed of the centre in pixels per frame)

    Two steps per frame:
      predict()  moves the box on by its speed. Uncertainty grows.
      update()   corrects the box with a measurement. Uncertainty shrinks.

    The gain K decides how much to trust the measurement. It is close to 1 when
    the prediction is uncertain, and close to 0 when the measurement is noisy.
    """

    def __init__(self, box: np.ndarray) -> None:
        """box is [cx, cy, w, h]."""
        self.x = np.concatenate([np.asarray(box, dtype=float), [0.0, 0.0]])

        # H picks out the part we can measure: cx, cy, w, h.
        self.H = np.eye(4, 6)

        # P is the uncertainty of the state. The speed is unknown at first.
        self.P = np.diag([4.0, 4.0, 9.0, 9.0, 25.0, 25.0])

        # Q: how much the true state can change by itself in one frame.
        self.Q = np.diag([0.5, 0.5, 0.5, 0.5, 0.05, 0.05])

        # R: how noisy the measured boxes are.
        self.R = np.diag([4.0, 4.0, 16.0, 16.0])

    @property
    def box(self) -> np.ndarray:
        return self.x[:4].copy()

    def predict(self, frames: float = 1.0) -> np.ndarray:
        """
        Move on by some frames. It is more than 1 when a slow detector had to
        skip camera images.
        """
        # F moves the state on: cx += vx * frames, cy += vy * frames.
        F = np.eye(6)
        F[0, 4] = F[1, 5] = frames
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q * frames
        return self.box

    @property
    def speed(self) -> np.ndarray:
        """[vx, vy] in pixels per camera frame."""
        return self.x[4:].copy()

    def update(self, box: np.ndarray) -> np.ndarray:
        residual = np.asarray(box, dtype=float) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ residual
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return self.box
