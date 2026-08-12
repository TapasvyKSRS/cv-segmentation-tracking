from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.demo_data import generate_demo
from src.metrics import centroid_error, dice_score, iou_score
from src.segment import MOG2Segmenter, TorchvisionDeepLabSegmenter
from src.track import CentroidTracker
from src.optical_flow import OpticalFlowTracker
from src.visualize import draw_tracking, overlay_mask
from src.plot_results import (
    plot_segmentation_metrics,
    plot_tracking_errors,
)


def mask_centroid(mask: np.ndarray) -> tuple[int, int] | None:
    moments = cv2.moments(mask)
    if moments["m00"] == 0:
        return None
    return (
        int(moments["m10"] / moments["m00"]),
        int(moments["m01"] / moments["m00"]),
    )


def build_segmenter(name: str):
    if name == "mog2":
        return MOG2Segmenter()
    if name == "deeplab":
        return TorchvisionDeepLabSegmenter()
    raise ValueError(f"Unknown segmenter: {name}")


def run_pipeline(
    input_video: str,
    output_video: str,
    output_csv: str,
    segmenter_name: str = "mog2",
    gt_mask_dir: str | None = None,
    eval_start_frame: int = 0,
) -> None:
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(output_video).parent.mkdir(parents=True, exist_ok=True)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)

    # Use MJPG/AVI for reliable local video writing across platforms.
    output_video = str(Path(output_video).with_suffix(".avi"))

    writer = cv2.VideoWriter(
        output_video,
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"Could not create output video: {output_video}"
        )

    
    segmenter = build_segmenter(segmenter_name)
    tracker = CentroidTracker()
    optical_flow_tracker = OpticalFlowTracker()

    rows = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        mask = segmenter(frame)
        track = tracker.update(mask)

        # Create a mask containing only the currently tracked object.
        target_mask = np.zeros_like(mask)

        if track.bbox is not None:
            x, y, w, h = track.bbox

            target_mask[
                y:y + h,
                x:x + w,
            ] = mask[
                y:y + h,
                x:x + w,
            ]

        flow_centroid = None

        if frame_idx >= eval_start_frame:
            flow_centroid = optical_flow_tracker.update(frame, target_mask)

        iou = None
        dice = None
        c_err = None
        flow_err = None

        if gt_mask_dir is not None and frame_idx >= eval_start_frame:
            gt_path = Path(gt_mask_dir) / f"{frame_idx:06d}.png"
            if gt_path.exists():
                gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
                if gt is not None:
                    _, gt = cv2.threshold(gt, 127, 255, cv2.THRESH_BINARY)
                    iou = iou_score(mask, gt)
                    dice = dice_score(mask, gt)
                    c_err = centroid_error(track.centroid, mask_centroid(gt))
                    flow_err = centroid_error(flow_centroid, mask_centroid(gt))

        vis = overlay_mask(frame, mask)
        vis = draw_tracking(vis, track.centroid, track.bbox, tracker.path)

        # Draw the individual Lucas-Kanade optical-flow feature points.
        if optical_flow_tracker.current_points is not None:
            for point in optical_flow_tracker.current_points.reshape(-1, 2):
                x, y = point.ravel()

                cv2.circle(
                    vis,
                    (int(x), int(y)),
                    5,
                    (255, 0, 255),
                    -1,
                )

                cv2.circle(
                    vis,
                    (int(x), int(y)),
                    7,
                    (255, 255, 255),
                    1,
                )

        if flow_centroid is not None:
            cv2.circle(vis, flow_centroid, 6, (255, 0, 255), -1)
            cv2.putText(
                vis,
                "Optical Flow",
                (flow_centroid[0] + 8, flow_centroid[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
             0.5,
             (255, 0, 255),
             1,
             cv2.LINE_AA,
       )

        if len(optical_flow_tracker.path) >= 2:
           flow_points = np.array(
               optical_flow_tracker.path,
               dtype=np.int32,
           ).reshape((-1, 1, 2))

           cv2.polylines(
               vis,
               [flow_points],
               isClosed=False,
               color=(255, 0, 255),
               thickness=2,
            )

        label = f"frame={frame_idx}"
        if iou is not None:
            label += f"  IoU={iou:.3f}  Dice={dice:.3f}"
        cv2.putText(
            vis,
            label,
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        writer.write(vis)

        rows.append(
            {
                "frame": frame_idx,
                "centroid_x": None if track.centroid is None else track.centroid[0],
                "centroid_y": None if track.centroid is None else track.centroid[1],
                "bbox_x": None if track.bbox is None else track.bbox[0],
                "bbox_y": None if track.bbox is None else track.bbox[1],
                "bbox_w": None if track.bbox is None else track.bbox[2],
                "bbox_h": None if track.bbox is None else track.bbox[3],
                "contour_area": track.area,
                "iou": iou,
                "dice": dice,
                "centroid_error_px": c_err,
                "optical_flow_error_px": flow_err,
            }
        )

        frame_idx += 1

    cap.release()
    writer.release()

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) if rows else [
            "frame",
            "centroid_x",
            "centroid_y",
            "bbox_x",
            "bbox_y",
            "bbox_w",
            "bbox_h",
            "contour_area",
            "iou",
            "dice",
            "centroid_error_px",
        ]
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    valid_iou = [r["iou"] for r in rows if r["iou"] is not None]
    valid_dice = [r["dice"] for r in rows if r["dice"] is not None]
    valid_err = [
        r["centroid_error_px"]
        for r in rows
        if r["centroid_error_px"] is not None
    ]
    valid_flow_err = [
        r["optical_flow_error_px"]
        for r in rows
        if r["optical_flow_error_px"] is not None
    ]

    print(f"Processed {frame_idx} frames")
    print(f"Output video: {output_video}")
    print(f"Results CSV:  {output_csv}")

    if valid_iou:
        print(f"Mean IoU:      {np.mean(valid_iou):.4f}")
        print(f"Mean Dice:     {np.mean(valid_dice):.4f}")
    if valid_err:
        print(f"Mean centroid error: {np.mean(valid_err):.2f} px")
    if valid_flow_err:
        print(f"Mean optical-flow error: {np.mean(valid_flow_err):.2f} px")

    summary = {
        "frames_processed": frame_idx,
        "evaluation_start_frame": eval_start_frame,
        "evaluated_frames": len(valid_iou),
        "mean_iou": None if not valid_iou else float(np.mean(valid_iou)),
        "mean_dice": None if not valid_dice else float(np.mean(valid_dice)),
        "mean_centroid_error_px": None if not valid_err else float(np.mean(valid_err)),
        "mean_optical_flow_error_px": None if not valid_flow_err else float(np.mean(valid_flow_err)),
    }
    summary_path = str(Path(output_csv).with_name("metrics_summary.json"))
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    
    print(f"Metrics JSON: {summary_path}")

    plot_tracking_errors(
        output_csv,
        "outputs/tracking_error_comparison.png",
    )

    plot_segmentation_metrics(
        output_csv,
        "outputs/segmentation_metrics.png",
    )

    print("Tracking plot: outputs/tracking_error_comparison.png")
    print("Segmentation plot: outputs/segmentation_metrics.png")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Object segmentation, centroid tracking, and evaluation pipeline."
    )
    parser.add_argument("--input", type=str, default="data/demo.mp4")
    parser.add_argument("--output-video", type=str, default="outputs/tracked.mp4")
    parser.add_argument("--output-csv", type=str, default="outputs/results.csv")
    parser.add_argument("--segmenter", choices=["mog2", "deeplab"], default="mog2")
    parser.add_argument("--gt-mask-dir", type=str, default="data/demo_masks")
    parser.add_argument("--eval-start-frame", type=int, default=0)
    parser.add_argument(
        "--generate-demo",
        action="store_true",
        help="Generate a synthetic demo video and ground-truth masks first.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.generate_demo:
        generate_demo(args.input, args.gt_mask_dir)
        if args.eval_start_frame == 0:
            args.eval_start_frame = 20

    run_pipeline(
        input_video=args.input,
        output_video=args.output_video,
        output_csv=args.output_csv,
        segmenter_name=args.segmenter,
        gt_mask_dir=args.gt_mask_dir if args.gt_mask_dir else None,
        eval_start_frame=args.eval_start_frame,
    )
