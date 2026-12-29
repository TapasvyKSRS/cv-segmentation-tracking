"""Detector and tracker together, for images that arrive one by one."""

from __future__ import annotations

import numpy as np

from src.multi_pipeline import DETECTORS, detections_for_tracker
from src.multi_track import MultiObjectTracker, Track, find_boxes
from src.segment import MOG2Segmenter


class OnlineTracker:
    """
    detector: "fast" or "accurate" (Faster R-CNN, needs PyTorch), or "mog2"
              (background subtraction, needs a static camera and no PyTorch)
    frame_time: seconds that count as one frame for the motion model
    """

    def __init__(self, detector: str = "fast", frame_time: float = 0.1) -> None:
        self.frame_time = frame_time
        self.last_time: float | None = None

        if detector == "mog2":
            self.segmenter = MOG2Segmenter()
        else:
            # Imported here, so that "mog2" works without PyTorch.
            from src.detector import PersonDetector, load_model

            self.segmenter = None
            self.detector = PersonDetector(load_model(detector))
            self.settings = DETECTORS["rcnn" if detector == "accurate" else "rcnn-fast"]
        self.reset()

    def reset(self) -> None:
        self.last_time = None
        if self.segmenter is not None:
            self.tracker = MultiObjectTracker()
        else:
            self.tracker = self.settings.make_tracker()

    def step(self, frame_bgr: np.ndarray, time: float) -> list[Track]:
        """time: when the image was taken, in seconds. Returns visible tracks."""
        if self.last_time is not None and time <= self.last_time:
            self.reset()  # Time went back, for example because a video restarted.
        passed = 1.0
        if self.last_time is not None:
            passed = (time - self.last_time) / self.frame_time
        self.last_time = time

        if self.segmenter is not None:
            tracks = self.tracker.update(
                find_boxes(self.segmenter(frame_bgr)), frames=passed
            )
        else:
            tracks = self.tracker.update(
                *detections_for_tracker(
                    frame_bgr, self.detector(frame_bgr), self.settings
                ),
                frames=passed,
            )
        return [t for t in tracks if t.visible]

    def box_after(self, track: Track, seconds: float) -> np.ndarray:
        """[cx, cy, w, h], moved on to where the person should be by then."""
        box = track.box
        box[:2] += track.box_speed * seconds / self.frame_time
        return box
