"""The main loop for multi-object tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.appearance import color_features
from src.matching import without_duplicates
from src.mot_files import Boxes, MotBox, read_mot, write_mot
from src.mot_metrics import evaluate_tracks
from src.multi_track import MultiObjectTracker, Track, find_boxes
from src.segment import build_segmenter
from src.video import create_video, open_video
from src.visualize import draw_text, draw_tracks, overlay_mask


@dataclass(frozen=True)
class DetectionSettings:
    """
    How to use detections from a file. Scores go from 0 to 100, but they mean
    something different for every detector, so each one needs its own limits.

    All limits were chosen on other MOT15 videos (see README), never on the
    benchmark video that is reported there.
    """

    min_score: float  # Boxes below this are ignored.
    new_track_score: float  # Only boxes from here on can start a track.
    max_overlap: float  # Of two boxes that overlap more, the better one stays.
    max_cost: float  # How far a person may be from the prediction.
    appearance_weight: float = 1.0

    def make_tracker(self, **changes) -> MultiObjectTracker:
        options = dict(
            max_cost=self.max_cost,
            new_track_score=self.new_track_score,
            appearance_weight=self.appearance_weight,
            # Merge handling is made for blobs. A detector gives one box per
            # person, also in a group, so there is nothing to merge.
            handle_merges=False,
        )
        return MultiObjectTracker(**{**options, **changes})


DETECTORS = {
    # Faster R-CNN from detect.py, with --model accurate. It is very sure of
    # most people, so the limits are high.
    "rcnn": DetectionSettings(
        min_score=95, new_track_score=99, max_overlap=0.5, max_cost=0.3
    ),
    # The same with --model fast. The small model is less sure of people.
    "rcnn-fast": DetectionSettings(
        min_score=70, new_track_score=95, max_overlap=0.5, max_cost=0.3
    ),
    # The detections that are supplied with MOT15.
    "mot15": DetectionSettings(
        min_score=0, new_track_score=20, max_overlap=0.4, max_cost=0.4
    ),
}


def track_to_box(track: Track) -> MotBox:
    cx, cy, w, h = track.box
    return MotBox(track.id, cx - w / 2, cy - h / 2, w, h)


def to_centers(boxes: list[MotBox]) -> np.ndarray:
    """Corner boxes from a file -> [cx, cy, w, h] for the tracker."""
    return np.array(
        [[b.x + b.w / 2, b.y + b.h / 2, b.w, b.h] for b in boxes], dtype=float
    ).reshape(-1, 4)


def detections_for_tracker(
    frame: np.ndarray, found: list[MotBox], settings: DetectionSettings
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop unsure boxes and duplicates. Returns boxes, scores and colours."""
    found = [d for d in found if d.flag >= settings.min_score]
    boxes = to_centers(found)
    scores = np.array([d.flag for d in found])
    keep = without_duplicates(boxes, scores, settings.max_overlap)
    boxes, scores = boxes[keep], scores[keep]
    return boxes, scores, color_features(frame, boxes)


def track_video(
    input_video: str | Path,
    tracker: MultiObjectTracker,
    segmenter_name: str = "mog2",
    output_video: str | Path | None = None,
    detections: Boxes | None = None,
    settings: DetectionSettings = DETECTORS["rcnn"],
) -> tuple[Boxes, int]:
    """
    Track everyone in a video. Returns the boxes and the frame count.

    The people come from the segmentation, or from `detections` if given.
    `settings` say which of the detections to use.
    """
    cap = open_video(input_video)
    segmenter = build_segmenter(segmenter_name) if detections is None else None
    writer = None
    if output_video is not None:
        size = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        writer = create_video(output_video, cap.get(cv2.CAP_PROP_FPS) or 20.0, size)

    result: Boxes = {}
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1

        if segmenter is not None:
            mask = segmenter(frame)
            tracks = tracker.update(find_boxes(mask))
        else:
            mask = None
            tracks = tracker.update(
                *detections_for_tracker(frame, detections.get(index, []), settings)
            )
        # A missing person is only a guess, so it is not part of the result.
        result[index] = [track_to_box(t) for t in tracks if t.visible]

        if writer is not None:
            vis = frame if mask is None else overlay_mask(frame, mask, alpha=0.2)
            draw_tracks(vis, tracks)
            draw_text(vis, f"frame {index - 1}  people {len(result[index])}", (16, 28))
            writer.write(vis)

    cap.release()
    if writer is not None:
        writer.release()
    if index == 0:
        raise RuntimeError(f"No frames could be read from {input_video}")
    return result, index


def run_multi_pipeline(
    input_video: str | Path,
    output_dir: str | Path,
    segmenter_name: str = "mog2",
    truth_path: str | Path | None = None,
    detection_path: str | Path | None = None,
    detector: str = "rcnn",
    official_rules: bool = False,
) -> dict:
    """Process one video. All results go to output_dir. Returns the summary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    settings = DETECTORS[detector]
    tracker = (
        MultiObjectTracker() if detection_path is None else settings.make_tracker()
    )
    result, frames = track_video(
        input_video,
        tracker,
        segmenter_name,
        output_dir / "tracked.avi",
        read_mot(detection_path) if detection_path is not None else None,
        settings,
    )

    lengths: dict[int, int] = {}
    for boxes in result.values():
        for box in boxes:
            lengths[box.id] = lengths.get(box.id, 0) + 1

    summary = {
        "frames_processed": frames,
        "ids_given": tracker.ids_given,
        "mean_people_per_frame": round(sum(lengths.values()) / frames, 2),
        "median_track_length": float(np.median(list(lengths.values()) or [0])),
    }
    if truth_path is not None:
        truth = read_mot(truth_path)
        summary.update(
            evaluate_tracks(truth, result, drop_unscored=not official_rules)
        )

    write_mot(output_dir / "tracks.txt", result)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
