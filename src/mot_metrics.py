"""
Scores for multi-object tracking.

MOTA counts mistakes: 1 - (misses + false positives + ID switches) / objects.
     It mostly shows how good the detections are. It can be negative.
IDF1 asks whether each person kept the same ID for the whole video.
HOTA balances both: how well people are found (DetA) and how well their IDs are
     kept (AssA). It is the mean over 19 levels of strictness for the overlap.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.mot_files import Boxes, MotBox


def iou_matrix(a: list[MotBox], b: list[MotBox]) -> np.ndarray:
    """IoU of every box in a with every box in b."""
    if not a or not b:
        return np.zeros((len(a), len(b)))
    p = np.array([[o.x, o.y, o.x + o.w, o.y + o.h] for o in a])[:, None]
    q = np.array([[o.x, o.y, o.x + o.w, o.y + o.h] for o in b])[None]
    size = np.clip(
        np.minimum(p[..., 2:], q[..., 2:]) - np.maximum(p[..., :2], q[..., :2]),
        0, None,
    )
    overlap = size.prod(axis=-1)
    area_p = (p[..., 2:] - p[..., :2]).prod(axis=-1)
    area_q = (q[..., 2:] - q[..., :2]).prod(axis=-1)
    return overlap / (area_p + area_q - overlap)


def _match(iou: np.ndarray, min_iou: float) -> list[tuple[int, int]]:
    """As many pairs as possible, and among those the best overlap."""
    score = np.where(iou >= min_iou, 1000 + iou, 0)
    rows, cols = linear_sum_assignment(score, maximize=True)
    return [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= min_iou]


def _scored_boxes(
    gt: list[MotBox], pred: list[MotBox], min_iou: float, drop_unscored: bool
) -> tuple[list[MotBox], list[MotBox]]:
    """Take out ground truth with flag 0, and the results that belong to it."""
    if drop_unscored:
        pairs = _match(iou_matrix(gt, pred), min_iou)
        unscored = {c for r, c in pairs if not gt[r].flag}
        pred = [p for i, p in enumerate(pred) if i not in unscored]
    return [g for g in gt if g.flag], pred


def evaluate_tracks(
    truth: Boxes,
    result: Boxes,
    min_iou: float = 0.5,
    drop_unscored: bool = True,
) -> dict:
    """
    drop_unscored: a result on a "do not score" box is neither right nor wrong.
    The official MOT15 rules are stricter and count it as a false positive, so
    use False to get the official MOT15 numbers.
    """
    objects = misses = false_positives = switches = predictions = 0
    last_id: dict[int, int] = {}  # true ID -> ID it was last tracked with
    shared: dict[tuple[int, int], int] = {}  # frames that two IDs overlap

    frames = [
        _scored_boxes(truth.get(f, []), result.get(f, []), min_iou, drop_unscored)
        for f in sorted(set(truth) | set(result))
    ]

    for gt, pred in frames:
        iou = iou_matrix(gt, pred)
        objects += len(gt)
        predictions += len(pred)
        for r, c in np.argwhere(iou >= min_iou):
            key = (gt[r].id, pred[c].id)
            shared[key] = shared.get(key, 0) + 1

        # An ID that still fits is kept, before other pairs are considered.
        pred_index = {p.id: i for i, p in enumerate(pred)}
        kept = []
        for r, g in enumerate(gt):
            c = pred_index.get(last_id.get(g.id))
            if c is not None and iou[r, c] >= min_iou and c not in [k[1] for k in kept]:
                kept.append((r, c))
        for r, c in kept:
            iou[r, :] = iou[:, c] = 0
        pairs = kept + _match(iou, min_iou)

        misses += len(gt) - len(pairs)
        false_positives += len(pred) - len(pairs)
        for r, c in pairs:
            true_id, new_id = gt[r].id, pred[c].id
            if true_id in last_id and last_id[true_id] != new_id:
                switches += 1
            last_id[true_id] = new_id

    if objects == 0:
        raise ValueError("The ground truth contains no boxes to score")

    # IDF1: pair each true ID with one result ID for the whole video.
    true_ids = sorted({t for t, _ in shared})
    pred_ids = sorted({p for _, p in shared})
    table = np.zeros((len(true_ids), len(pred_ids)))
    for (t, p), count in shared.items():
        table[true_ids.index(t), pred_ids.index(p)] = count
    rows, cols = linear_sum_assignment(table, maximize=True)
    correct = table[rows, cols].sum()

    return {
        **_hota(frames),
        "mota": round(1 - (misses + false_positives + switches) / objects, 4),
        "idf1": round(float(2 * correct / (objects + predictions)), 4),
        "id_switches": switches,
        "recall": round(1 - misses / objects, 4),
        "precision": round(
            (predictions - false_positives) / predictions, 4
        ) if predictions else 0.0,
        "misses": misses,
        "false_positives": false_positives,
        "objects": objects,
    }


def _hota(frames: list[tuple[list[MotBox], list[MotBox]]]) -> dict:
    """HOTA, DetA and AssA (Luiten et al., 2020)."""
    gt_index: dict[int, int] = {}
    pred_index: dict[int, int] = {}
    data = []
    for gt, pred in frames:
        rows = [gt_index.setdefault(g.id, len(gt_index)) for g in gt]
        cols = [pred_index.setdefault(p.id, len(pred_index)) for p in pred]
        data.append((np.array(rows, int), np.array(cols, int), iou_matrix(gt, pred)))

    if not pred_index:
        return {"hota": 0.0, "deta": 0.0, "assa": 0.0}

    # How well do two IDs fit together over the whole video?
    gt_count = np.zeros((len(gt_index), 1))
    pred_count = np.zeros((1, len(pred_index)))
    together = np.zeros((len(gt_index), len(pred_index)))
    for rows, cols, iou in data:
        gt_count[rows] += 1
        pred_count[:, cols] += 1
        total = iou.sum(0, keepdims=True) + iou.sum(1, keepdims=True) - iou
        share = np.divide(iou, total, out=np.zeros_like(iou), where=total > 0)
        together[np.ix_(rows, cols)] += share
    alignment = together / (gt_count + pred_count - together)

    levels = np.arange(0.05, 0.99, 0.05)
    correct = np.zeros((len(levels), *together.shape))
    for rows, cols, iou in data:
        # Prefer pairs of IDs that fit over the whole video, then the overlap.
        r, c = linear_sum_assignment(
            alignment[np.ix_(rows, cols)] * iou, maximize=True
        )
        for k, level in enumerate(levels):
            ok = iou[r, c] >= level - np.finfo(float).eps
            correct[k, rows[r[ok]], cols[c[ok]]] += 1

    hits = correct.sum(axis=(1, 2))
    deta = hits / (gt_count.sum() + pred_count.sum() - hits)
    # For each hit: how much of both tracks do these two IDs share?
    shared = correct / (gt_count + pred_count - correct)
    assa = (correct * shared).sum(axis=(1, 2)) / np.maximum(hits, 1)
    return {
        "hota": round(float(np.sqrt(deta * assa).mean()), 4),
        "deta": round(float(deta.mean()), 4),
        "assa": round(float(assa.mean()), 4),
    }
