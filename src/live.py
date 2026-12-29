"""
What would a robot see? Simulates a live camera with a slow detector.

A normal evaluation waits for the detector on every frame. A camera does not
wait: while the detector is busy, images are skipped, and when it is done, people
have already moved on. Here, the result for each camera frame is what the
tracker would really know at that moment.
"""

from __future__ import annotations

import cv2

from src.mot_files import Boxes, MotBox
from src.multi_pipeline import DetectionSettings, detections_for_tracker
from src.video import open_video


def simulate_live(
    video: str,
    detections: Boxes,
    settings: DetectionSettings,
    detector_fps: float,
    camera_fps: float | None = None,
    compensate: bool = True,
) -> tuple[Boxes, int]:
    """
    compensate: use the real time between images, and move every box on to where
    the person should be now. Returns the boxes, and how many frames were used.
    """
    cap = open_video(video)
    camera_fps = camera_fps or cap.get(cv2.CAP_PROP_FPS)
    delay = camera_fps / detector_fps  # Measured in camera frames.

    tracker = settings.make_tracker()
    result: Boxes = {}
    shown: list = []  # Tracks that are known now, and the frame they are from.
    shown_from = 0
    waiting: list = []  # Results that are not ready yet: (ready at, frame, tracks)
    free_at = 0.0  # When the detector can take the next image.
    last_used = None
    used = 0
    index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # The detector always takes the newest image. This one is the newest
        # until the next one arrives at index + 1.
        if free_at < index + 1:
            free_at = max(free_at, index) + delay
            boxes, scores, colors = detections_for_tracker(
                frame, detections.get(index + 1, []), settings
            )
            passed = 1 if last_used is None else index - last_used
            tracks = tracker.update(
                boxes, scores, colors, frames=passed if compensate else 1
            )
            # Copy what is needed, because the tracks change later.
            found = [(t.id, t.box, t.box_speed) for t in tracks if t.visible]
            waiting.append((free_at, index, found))
            last_used, used = index, used + 1

        while waiting and waiting[0][0] <= index + 1e-6:
            _, shown_from, shown = waiting.pop(0)

        ahead = index - shown_from if compensate else 0
        result[index + 1] = [
            MotBox(
                track_id,
                box[0] + speed[0] * ahead - box[2] / 2,
                box[1] + speed[1] * ahead - box[3] / 2,
                box[2],
                box[3],
            )
            for track_id, box, speed in shown
        ]
        index += 1

    cap.release()
    return result, used
