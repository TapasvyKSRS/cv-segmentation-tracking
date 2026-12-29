"""Open and create video files in a way that works on every platform."""

from __future__ import annotations

from pathlib import Path

import cv2


def open_video(path: str | Path) -> cv2.VideoCapture:
    # OpenCV's own MJPEG reader handles the AVI files made by create_video.
    if Path(path).suffix.lower() == ".avi":
        cap = cv2.VideoCapture(str(path), cv2.CAP_OPENCV_MJPEG)
        if cap.isOpened():
            return cap

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    return cap


def create_video(
    path: str | Path, fps: float, size: tuple[int, int]
) -> cv2.VideoWriter:
    """
    Create an AVI file with MJPG frames. `size` is (width, height).

    This writer is part of OpenCV itself. Other formats, such as mp4, need
    FFmpeg, which some OpenCV builds for macOS do not include. The files are
    larger, but they can be written everywhere.
    """
    if Path(path).suffix.lower() != ".avi":
        raise ValueError(f"The file name must end with .avi: {path}")

    writer = cv2.VideoWriter(
        str(path), cv2.CAP_OPENCV_MJPEG,
        cv2.VideoWriter_fourcc(*"MJPG"), fps, size,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {path}")
    return writer
