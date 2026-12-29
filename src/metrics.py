"""Scores that compare predictions with ground truth."""

from __future__ import annotations

import numpy as np


def iou_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Overlap / union of two masks. 1.0 is perfect, 0.0 is no overlap."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0  # Both masks are empty, so they agree.
    return float(np.logical_and(pred, gt).sum() / union)


def dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """2 * overlap / (size of both masks)."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, gt).sum() / total)


def centroid_error(
    pred_centroid: tuple[float, float] | None,
    gt_centroid: tuple[float, float] | None,
) -> float | None:
    """Distance in pixels, or None if either point is missing."""
    if pred_centroid is None or gt_centroid is None:
        return None
    return float(
        np.hypot(
            pred_centroid[0] - gt_centroid[0],
            pred_centroid[1] - gt_centroid[1],
        )
    )


def success_rate(
    errors: list[float | None],
    target_visible: list[bool],
    max_error_px: float = 20.0,
) -> float | None:
    """
    Share of frames with a visible target where the tracker was close to it.

    A mean error only covers frames where the tracker gave an answer, so a
    tracker that loses the target can still have a low mean. Here, a frame
    without an answer counts as a failure.
    """
    visible = [e for e, seen in zip(errors, target_visible) if seen]
    if not visible:
        return None
    hits = sum(e is not None and e <= max_error_px for e in visible)
    return hits / len(visible)
