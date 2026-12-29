"""Drawing on video frames."""

from __future__ import annotations

import cv2
import numpy as np

from src.multi_track import Track
from src.track import Point, TrackResult

GREEN, CYAN, RED = (0, 255, 0), (255, 255, 0), (0, 0, 255)
MAGENTA, WHITE = (255, 0, 255), (255, 255, 255)


def _to_pixel(point) -> tuple[int, int]:
    return int(round(float(point[0]))), int(round(float(point[1])))


def _draw_path(vis: np.ndarray, path: list[Point], color) -> None:
    if len(path) >= 2:
        points = np.rint(np.array(path)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [points], False, color, 2, cv2.LINE_AA)


def overlay_mask(
    frame: np.ndarray, mask: np.ndarray, alpha: float = 0.35
) -> np.ndarray:
    overlay = frame.copy()
    overlay[mask > 0] = GREEN
    return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)


def draw_track(vis: np.ndarray, track: TrackResult, path: list[Point]) -> None:
    """Red: contour tracker. A hollow circle is a prediction, not a detection."""
    _draw_path(vis, path, RED)
    if track.bbox is not None:
        x, y, w, h = track.bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), CYAN, 2)
        draw_text(vis, f"ID {track.track_id}", (x, max(y - 6, 12)), CYAN, 0.5)
    if track.centroid is not None:
        cv2.circle(vis, _to_pixel(track.centroid), 5, RED, -1)
    if track.predicted is not None:
        cv2.circle(vis, _to_pixel(track.predicted), 12, RED, 2, cv2.LINE_AA)


def draw_flow(
    vis: np.ndarray,
    centroid: Point | None,
    points: np.ndarray | None,
    path: list[Point],
) -> None:
    """Magenta: optical flow. Small dots are the feature points."""
    if centroid is None:
        return
    _draw_path(vis, path, MAGENTA)
    if points is not None:
        for point in points:
            cv2.circle(vis, _to_pixel(point), 2, MAGENTA, -1)
    cv2.circle(vis, _to_pixel(centroid), 5, MAGENTA, -1)
    cv2.circle(vis, _to_pixel(centroid), 6, WHITE, 1, cv2.LINE_AA)


def id_color(track_id: int) -> tuple[int, int, int]:
    """A bright colour that is always the same for the same ID."""
    hue = (track_id * 67) % 180  # Steps of 67 keep neighbouring IDs apart.
    pixel = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)
    return tuple(int(c) for c in pixel[0, 0])


def draw_tracks(vis: np.ndarray, tracks: list[Track]) -> None:
    """
    One colour per ID. Thick box: tracked. Thin box: shares a blob with
    somebody else. Only a circle: not visible, predicted position.
    """
    for track in tracks:
        color = id_color(track.id)
        cx, cy, w, h = track.box
        if not track.visible:
            cv2.circle(vis, _to_pixel((cx, cy)), 8, color, 1, cv2.LINE_AA)
            continue
        _draw_path(vis, track.path, color)
        top_left = _to_pixel((cx - w / 2, cy - h / 2))
        bottom_right = _to_pixel((cx + w / 2, cy + h / 2))
        thickness = 2 if track.state == "tracked" else 1
        cv2.rectangle(vis, top_left, bottom_right, color, thickness)
        draw_text(vis, str(track.id), (top_left[0], max(top_left[1] - 5, 12)), color)


def draw_text(
    vis: np.ndarray, text: str, origin: tuple[int, int], color=WHITE,
    scale: float = 0.6,
) -> None:
    cv2.putText(
        vis, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA
    )
