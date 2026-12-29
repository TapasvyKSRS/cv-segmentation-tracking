"""Tracking many objects at once, each with its own ID."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.appearance import appearance_cost
from src.kalman import BoxKalmanFilter
from src.matching import MATCHERS, distance_cost


def find_boxes(mask: np.ndarray, min_area: float = 150.0) -> np.ndarray:
    """One [cx, cy, w, h] box per blob in the mask, as an (N, 4) array."""
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append([x + w / 2, y + h / 2, w, h])
    return np.array(boxes, dtype=float).reshape(-1, 4)


@dataclass
class Track:
    """
    state is one of:
      "tentative"  just appeared, could still be noise
      "tracked"    matched to its own blob in this frame
      "merged"     inside a blob that it shares with another track
      "missing"    no blob found, only predicted
    """

    filter: BoxKalmanFilter
    id: int | None = None  # Given once the track is confirmed.
    state: str = "tentative"
    hits: int = 1
    missed: float = 0  # Camera frames since the last match.
    path: list[tuple[float, float]] = field(default_factory=list)
    colors: np.ndarray | None = None  # Average look, see appearance.py.

    @property
    def box(self) -> np.ndarray:
        return self.filter.box

    @property
    def box_speed(self) -> np.ndarray:
        return self.filter.speed

    @property
    def visible(self) -> bool:
        return self.state in ("tracked", "merged")


class MultiObjectTracker:
    """
    Every frame:
      1. Predict where each track should be now.
      2. Find blobs that contain several tracks. Those people overlap, so their
         tracks follow the prediction until the blob splits again.
      3. Match the other tracks and blobs.
      4. Update the matched tracks, and start a new one for each unused blob.
      5. Remove tracks that were not seen for too long.

    `motion`, `matching` and `handle_merges` switch parts off, to measure what
    each of them contributes (see ablation.py).
    """

    def __init__(
        self,
        max_cost: float = 0.6,
        min_hits: int = 3,
        max_missed: int = 20,
        max_history: int = 60,
        motion: bool = True,
        matching: str = "hungarian",
        handle_merges: bool = True,
        new_track_score: float = 0.0,
        appearance_weight: float = 0.0,
    ) -> None:
        self.max_cost = max_cost
        self.min_hits = min_hits
        self.max_missed = max_missed
        self.max_history = max_history
        self.motion = motion
        self.match = MATCHERS[matching]
        self.handle_merges = handle_merges
        self.new_track_score = new_track_score
        self.appearance_weight = appearance_weight

        self.tracks: list[Track] = []
        self.ids_given = 0

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray | None = None,
        colors: np.ndarray | None = None,
        frames: float = 1.0,
    ) -> list[Track]:
        """
        boxes:  (N, 4) array of [cx, cy, w, h]
        scores: how sure the detector is of each box. An unsure box can continue
                a track, but only one over `new_track_score` can start one.
        colors: one row of colour features per box
        frames: camera frames since the last update, more than 1 if some were
                skipped
        Returns the confirmed tracks.
        """
        self.colors = colors
        self.frames = frames
        for track in self.tracks:
            if not self.motion:
                track.filter.x[4:] = 0.0  # Expect everyone to stand still.
            track.filter.predict(frames)

        merged_tracks, merged_boxes = self._find_merges(boxes)
        for t in merged_tracks:
            self.tracks[t].state = "merged"
            self.tracks[t].missed = 0

        free_tracks = [i for i in range(len(self.tracks)) if i not in merged_tracks]
        free_boxes = [i for i in range(len(boxes)) if i not in merged_boxes]
        used_boxes = set()

        # Confirmed tracks choose first, so that noise cannot take their blob.
        for confirmed in (True, False):
            group = [
                i for i in free_tracks
                if (self.tracks[i].id is not None) == confirmed
            ]
            left = [i for i in free_boxes if i not in used_boxes]
            used_boxes |= self._match_group(group, left, boxes)

        for i in free_boxes:
            sure = scores is None or scores[i] >= self.new_track_score
            if i not in used_boxes and sure:
                self.tracks.append(
                    Track(
                        BoxKalmanFilter(boxes[i]),
                        colors=None if colors is None else colors[i],
                    )
                )

        self._remove_old_tracks()

        for track in self.tracks:
            if track.visible:
                cx, cy = track.box[:2]
                track.path = (track.path + [(cx, cy)])[-self.max_history:]
        return [t for t in self.tracks if t.id is not None]

    def _find_merges(self, boxes: np.ndarray) -> tuple[set[int], set[int]]:
        """Blobs that contain two or more confirmed tracks."""
        merged_tracks: set[int] = set()
        merged_boxes: set[int] = set()
        if not self.handle_merges:
            return merged_tracks, merged_boxes

        for b, (cx, cy, w, h) in enumerate(boxes):
            inside = [
                i for i, t in enumerate(self.tracks)
                if t.id is not None
                and i not in merged_tracks
                and abs(t.box[0] - cx) <= w / 2
                and abs(t.box[1] - cy) <= h / 2
            ]
            if len(inside) < 2:
                continue
            # A normal-sized blob holds one person, even if a second track is
            # predicted there. Only a clearly larger one can hold several.
            largest = max(self.tracks[i].box[2] * self.tracks[i].box[3] for i in inside)
            if w * h > 1.3 * largest:
                merged_tracks.update(inside)
                merged_boxes.add(b)
        return merged_tracks, merged_boxes

    def _match_group(
        self, group: list[int], box_ids: list[int], boxes: np.ndarray
    ) -> set[int]:
        """Match some tracks to some boxes. Returns the boxes that were used."""
        pairs = []
        if group and box_ids:
            predicted = np.array([self.tracks[i].box for i in group])
            cost = distance_cost(predicted, boxes[box_ids])
            if self.colors is not None and self.appearance_weight > 0:
                looks = np.array([self.tracks[i].colors for i in group])
                too_far = cost > self.max_cost
                cost = cost + self.appearance_weight * appearance_cost(
                    looks, self.colors[box_ids]
                )
                cost[too_far] = np.inf
                pairs = self.match(cost, self.max_cost + self.appearance_weight)
            else:
                pairs = self.match(cost, self.max_cost)

        for t, b in pairs:
            track = self.tracks[group[t]]
            track.filter.update(boxes[box_ids[b]])
            if self.colors is not None:
                # A slow average, so that one bad box does not change the look.
                track.colors = (
                    0.9 * track.colors + 0.1 * self.colors[box_ids[b]]
                )
            track.hits += 1
            track.missed = 0
            if track.id is None and track.hits >= self.min_hits:
                self.ids_given += 1
                track.id = self.ids_given
            if track.id is not None:
                track.state = "tracked"

        matched = {group[t] for t, _ in pairs}
        for i in group:
            if i not in matched:
                self.tracks[i].missed += self.frames
                if self.tracks[i].id is not None:
                    self.tracks[i].state = "missing"
        return {box_ids[b] for _, b in pairs}

    def _remove_old_tracks(self) -> None:
        # A tentative track that misses one frame was probably noise.
        self.tracks = [
            t for t in self.tracks
            if t.missed <= (self.max_missed if t.id is not None else 0)
        ]
