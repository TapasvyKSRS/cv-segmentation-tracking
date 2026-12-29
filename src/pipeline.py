"""The main loop: read, segment, track, score, draw, save."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.demo_data import GT_TARGET
from src.metrics import centroid_error, dice_score, iou_score, success_rate
from src.optical_flow import OpticalFlowTracker
from src.plot_results import plot_segmentation_metrics, plot_tracking_errors
from src.segment import build_segmenter
from src.track import CentroidTracker, TrackResult, mask_centroid
from src.video import create_video, open_video
from src.visualize import draw_flow, draw_text, draw_track, overlay_mask


def run_pipeline(
    input_video: str | Path,
    output_dir: str | Path,
    segmenter_name: str = "mog2",
    gt_mask_dir: str | Path | None = None,
    eval_start_frame: int = 0,
) -> dict:
    """Process one video. All results go to output_dir. Returns the summary."""
    cap = open_video(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    writer = create_video(output_dir / "tracked.avi", fps, size)

    segmenter = build_segmenter(segmenter_name)
    tracker = CentroidTracker()
    flow_tracker = OpticalFlowTracker()
    rows: list[dict] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index = len(rows)

        mask = segmenter(frame)
        track = tracker.update(mask)
        flow_centroid = flow_tracker.update(
            frame, target_only(mask, track), track.track_id
        )

        gt = None
        if gt_mask_dir is not None and index >= eval_start_frame:
            gt = cv2.imread(
                str(Path(gt_mask_dir) / f"{index:06d}.png"), cv2.IMREAD_GRAYSCALE
            )
        scores = score_frame(mask, track, flow_centroid, gt)
        rows.append(make_row(index, track, scores))

        vis = overlay_mask(frame, mask)
        draw_flow(vis, flow_centroid, flow_tracker.points, flow_tracker.path)
        draw_track(vis, track, tracker.path)
        label = f"frame {index}  {track.status}"
        if scores["iou"] is not None:
            label += f"  IoU {scores['iou']:.2f}"
        draw_text(vis, label, (16, 28))
        writer.write(vis)

    cap.release()
    writer.release()
    if not rows:
        raise RuntimeError(f"No frames could be read from {input_video}")

    summary = summarize(rows, eval_start_frame)
    save_results(rows, summary, output_dir)
    return summary


def target_only(mask: np.ndarray, track: TrackResult) -> np.ndarray:
    """Keep only the mask pixels that belong to the tracked blob."""
    result = np.zeros_like(mask)
    if track.contour is not None:
        cv2.drawContours(result, [track.contour], -1, 255, -1)
    return cv2.bitwise_and(result, mask)


def score_frame(mask, track, flow_centroid, gt) -> dict:
    """Compare one frame with its ground truth. All None without one."""
    if gt is None:
        return dict(
            iou=None, dice=None, centroid_error_px=None,
            optical_flow_error_px=None, target_visible=None,
        )
    # Segmentation is scored on all moving objects, tracking on the target.
    gt_center = mask_centroid(np.where(gt == GT_TARGET, 255, 0).astype(np.uint8))
    return dict(
        iou=iou_score(mask, gt),
        dice=dice_score(mask, gt),
        centroid_error_px=centroid_error(track.centroid, gt_center),
        optical_flow_error_px=centroid_error(flow_centroid, gt_center),
        target_visible=gt_center is not None,
    )


def make_row(index: int, track: TrackResult, scores: dict) -> dict:
    cx, cy = track.centroid or (None, None)
    x, y, w, h = track.bbox or (None, None, None, None)
    return {
        "frame": index,
        "status": track.status,
        "track_id": track.track_id,
        "centroid_x": None if cx is None else round(cx, 2),
        "centroid_y": None if cy is None else round(cy, 2),
        "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
        "contour_area": track.area,
        **scores,
    }


def summarize(rows: list[dict], eval_start_frame: int) -> dict:
    def mean(column: str) -> float | None:
        values = [r[column] for r in rows if r[column] is not None]
        return round(float(np.mean(values)), 4) if values else None

    scored = [r for r in rows if r["target_visible"] is not None]
    visible = [r["target_visible"] for r in scored]

    def success(column: str) -> float | None:
        rate = success_rate([r[column] for r in scored], visible)
        return None if rate is None else round(rate, 4)

    count = lambda status: sum(r["status"] == status for r in rows)
    return {
        "frames_processed": len(rows),
        "frames_tracked": count("tracked"),
        "frames_predicted": count("predicted"),
        "frames_lost": count("lost"),
        "tracks_started": max((r["track_id"] or 0) for r in rows),
        "evaluation_start_frame": eval_start_frame,
        "evaluated_frames": len(scored),
        "mean_iou": mean("iou"),
        "mean_dice": mean("dice"),
        "mean_centroid_error_px": mean("centroid_error_px"),
        "mean_optical_flow_error_px": mean("optical_flow_error_px"),
        "centroid_success_rate": success("centroid_error_px"),
        "optical_flow_success_rate": success("optical_flow_error_px"),
    }


def save_results(rows: list[dict], summary: dict, output_dir: Path) -> None:
    with open(output_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # These write nothing when there is no ground truth to plot.
    plot_tracking_errors(rows, output_dir / "tracking_error.png")
    plot_segmentation_metrics(rows, output_dir / "segmentation.png")
