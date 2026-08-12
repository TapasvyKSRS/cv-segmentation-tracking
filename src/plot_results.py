from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


def _read_results(csv_path: str):
    frames = []
    centroid_errors = []
    flow_errors = []
    iou_values = []
    dice_values = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            frame = int(row["frame"])

            if row["centroid_error_px"]:
                frames.append(frame)
                centroid_errors.append(float(row["centroid_error_px"]))
                flow_errors.append(
                    float(row["optical_flow_error_px"])
                    if row["optical_flow_error_px"]
                    else None
                )
                iou_values.append(
                    float(row["iou"]) if row["iou"] else None
                )
                dice_values.append(
                    float(row["dice"]) if row["dice"] else None
                )

    return (
        frames,
        centroid_errors,
        flow_errors,
        iou_values,
        dice_values,
    )


def plot_tracking_errors(
    csv_path: str,
    output_path: str,
) -> None:
    (
        frames,
        centroid_errors,
        flow_errors,
        _,
        _,
    ) = _read_results(csv_path)

    valid_flow_frames = []
    valid_flow_errors = []

    for frame, error in zip(frames, flow_errors):
        if error is not None:
            valid_flow_frames.append(frame)
            valid_flow_errors.append(error)

    plt.figure(figsize=(10, 5))

    plt.plot(
        frames,
        centroid_errors,
        label="Contour centroid tracker",
        linewidth=2,
    )

    plt.plot(
        valid_flow_frames,
        valid_flow_errors,
        label="Lucas-Kanade optical flow",
        linewidth=2,
    )

    plt.xlabel("Frame")
    plt.ylabel("Centroid error (pixels)")
    plt.title("Tracking Error Comparison")
    plt.legend()
    plt.grid(alpha=0.3)

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_segmentation_metrics(
    csv_path: str,
    output_path: str,
) -> None:
    (
        frames,
        _,
        _,
        iou_values,
        dice_values,
    ) = _read_results(csv_path)

    valid_frames = []
    valid_iou = []
    valid_dice = []

    for frame, iou, dice in zip(
        frames,
        iou_values,
        dice_values,
    ):
        if iou is not None and dice is not None:
            valid_frames.append(frame)
            valid_iou.append(iou)
            valid_dice.append(dice)

    plt.figure(figsize=(10, 5))

    plt.plot(
        valid_frames,
        valid_iou,
        label="IoU",
        linewidth=2,
    )

    plt.plot(
        valid_frames,
        valid_dice,
        label="Dice",
        linewidth=2,
    )

    plt.xlabel("Frame")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.title("Segmentation Performance")
    plt.legend()
    plt.grid(alpha=0.3)

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()