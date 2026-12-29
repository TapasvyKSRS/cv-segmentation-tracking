"""Plots of the per-frame results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Draw to files, so no screen is needed.
import matplotlib.pyplot as plt


def _plot(rows, columns, ylabel, title, path, ylim=None) -> bool:
    """Plot {column: label}. Returns False, and writes no file, without data."""
    if all(row[c] is None for row in rows for c in columns):
        return False

    fig, ax = plt.subplots(figsize=(10, 5))
    frames = [row["frame"] for row in rows]
    for column, label in columns.items():
        # NaN leaves a visible gap where there is no value.
        values = [float("nan") if r[column] is None else r[column] for r in rows]
        ax.plot(frames, values, label=label, linewidth=2)
    ax.set(xlabel="Frame", ylabel=ylabel, title=title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def plot_tracking_errors(rows: list[dict], path: str | Path) -> bool:
    return _plot(
        rows,
        {
            "centroid_error_px": "Contour centroid tracker",
            "optical_flow_error_px": "Lucas-Kanade optical flow",
        },
        "Centroid error (pixels)",
        "Tracking error (gaps: no estimate, or target hidden)",
        path,
    )


def plot_segmentation_metrics(rows: list[dict], path: str | Path) -> bool:
    return _plot(
        rows, {"iou": "IoU", "dice": "Dice"}, "Score",
        "Segmentation performance", path, ylim=(0, 1.05),
    )
