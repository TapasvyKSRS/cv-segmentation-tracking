from __future__ import annotations

import numpy as np


def _to_bool(mask: np.ndarray) -> np.ndarray:
    return mask.astype(bool)


def iou_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = _to_bool(pred_mask)
    gt = _to_bool(gt_mask)

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    if union == 0:
        return 1.0
    return float(intersection / union)


def dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = _to_bool(pred_mask)
    gt = _to_bool(gt_mask)

    intersection = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()

    if denom == 0:
        return 1.0
    return float(2.0 * intersection / denom)


def centroid_error(
    pred_centroid: tuple[int, int] | None,
    gt_centroid: tuple[int, int] | None,
) -> float | None:
    if pred_centroid is None or gt_centroid is None:
        return None

    px, py = pred_centroid
    gx, gy = gt_centroid
    return float(np.hypot(px - gx, py - gy))
