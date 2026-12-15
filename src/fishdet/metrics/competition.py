"""Detection metric from the supplied CDC competition scoring description."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.50, 0.851, 0.05))


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute IoU for xyxy boxes, returning an (A, B) matrix."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    intersection = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def match_counts(ious: np.ndarray, threshold: float) -> tuple[int, int, int]:
    """Maximize match count first, then total IoU, as specified by the metric."""
    ious = np.asarray(ious, dtype=np.float64)
    n_gt, n_pred = ious.shape
    if not n_gt:
        return 0, n_pred, 0
    if not n_pred:
        return 0, 0, n_gt
    valid = ious >= threshold
    # A valid edge always beats an invalid edge; IoU breaks ties between
    # assignments with the same number of valid edges.
    cost = np.where(valid, -1.0 - ious / (min(n_gt, n_pred) + 1.0), 0.0)
    gt_idx, pred_idx = linear_sum_assignment(cost)
    tp = int(valid[gt_idx, pred_idx].sum())
    return tp, n_pred - tp, n_gt - tp


def score_counts(counts: dict[float, tuple[int, int, int]]) -> dict:
    per_threshold = {}
    for threshold in IOU_THRESHOLDS:
        tp, fp, fn = counts.get(threshold, (0, 0, 0))
        denominator = 2 * tp + fp + fn
        per_threshold[f"{threshold:.2f}"] = 2 * tp / denominator if denominator else 0.0
    return {"score": float(np.mean(list(per_threshold.values()))), "f1_by_iou": per_threshold}


def evaluate_records(records: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Pool frame-level counts, where each record is (GT xyxy, predicted xyxy)."""
    totals = {threshold: [0, 0, 0] for threshold in IOU_THRESHOLDS}
    for gt_boxes, pred_boxes in records:
        ious = iou_matrix(gt_boxes, pred_boxes)
        for threshold in IOU_THRESHOLDS:
            counts = match_counts(ious, threshold)
            for index, count in enumerate(counts):
                totals[threshold][index] += count
    return score_counts({threshold: tuple(values) for threshold, values in totals.items()})
