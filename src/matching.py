"""Decide which detection belongs to which track."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

Pairs = list[tuple[int, int]]


def distance_cost(tracks: np.ndarray, detections: np.ndarray) -> np.ndarray:
    """
    Cost of each (track, detection) pair. Boxes are [cx, cy, w, h].

    It is the distance between the centres, measured in box heights, plus a
    penalty for different heights. Dividing by the height makes the same limit
    work for people near the camera and far away.
    """
    t, d = tracks[:, None, :], detections[None, :, :]
    distance = np.hypot(t[..., 0] - d[..., 0], t[..., 1] - d[..., 1])
    size = np.maximum(t[..., 3], d[..., 3])
    return distance / size + 0.5 * np.abs(t[..., 3] - d[..., 3]) / size


def iou_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every [cx, cy, w, h] box in a with every box in b."""
    p, q = a[:, None, :], b[None, :, :]
    overlap = np.ones((len(a), len(b)))
    for center, size in ((0, 2), (1, 3)):
        low = np.maximum(p[..., center] - p[..., size] / 2, q[..., center] - q[..., size] / 2)
        high = np.minimum(p[..., center] + p[..., size] / 2, q[..., center] + q[..., size] / 2)
        overlap = overlap * np.clip(high - low, 0, None)
    return overlap / (p[..., 2] * p[..., 3] + q[..., 2] * q[..., 3] - overlap)


def without_duplicates(
    boxes: np.ndarray, scores: np.ndarray, max_iou: float
) -> np.ndarray:
    """
    Which boxes to keep, as a list of positions (non-maximum suppression).

    A detector often finds the same person twice. Go from the best score to the
    worst, and drop every box that overlaps a kept one too much.
    """
    overlap = iou_between(boxes, boxes)
    keep: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        if all(overlap[i, k] <= max_iou for k in keep):
            keep.append(int(i))
    return np.array(sorted(keep), dtype=int)


def hungarian_match(cost: np.ndarray, max_cost: float) -> Pairs:
    """The set of pairs with the lowest total cost."""
    # Pairs over the limit all get the same large cost, then are dropped. This
    # way they cannot push a good pair out.
    capped = np.where(cost <= max_cost, cost, 1e6)
    rows, cols = linear_sum_assignment(capped)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] <= max_cost]


def greedy_match(cost: np.ndarray, max_cost: float) -> Pairs:
    """Always take the cheapest pair that is left. Simple, but short-sighted."""
    cost = cost.copy()
    pairs: Pairs = []
    while cost.size and cost.min() <= max_cost:
        r, c = np.unravel_index(int(cost.argmin()), cost.shape)
        pairs.append((int(r), int(c)))
        cost[r, :] = np.inf
        cost[:, c] = np.inf
    return pairs


MATCHERS = {"hungarian": hungarian_match, "greedy": greedy_match}
