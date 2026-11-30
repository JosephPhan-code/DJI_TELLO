"""Vectorized IoU, Buffered-IoU (B-IoU for tiny drones), and SciPy linear assignment."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def expand_boxes_xyxy(
    boxes: np.ndarray, expand_ratio: float = 0.40, min_pad_px: float = 14.0
) -> np.ndarray:
    """Concentrically expands xyxy boxes so tiny 15-40px drones maintain overlap."""
    if boxes.size == 0:
        return boxes.reshape(0, 4).astype(np.float32)
    b = boxes.astype(np.float32, copy=True)
    w = np.maximum(1.0, b[:, 2] - b[:, 0])
    h = np.maximum(1.0, b[:, 3] - b[:, 1])
    pad_x = np.maximum(min_pad_px, expand_ratio * w)
    pad_y = np.maximum(min_pad_px, expand_ratio * h)
    b[:, 0] -= pad_x
    b[:, 1] -= pad_y
    b[:, 2] += pad_x
    b[:, 3] += pad_y
    return b


def iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Computes pairwise IoU matrix of shape (len(a), len(b))."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    a = boxes_a[:, None, :]  # (M, 1, 4)
    b = boxes_b[None, :, :]  # (1, N, 4)

    xx1 = np.maximum(a[..., 0], b[..., 0])
    yy1 = np.maximum(a[..., 1], b[..., 1])
    xx2 = np.minimum(a[..., 2], b[..., 2])
    yy2 = np.minimum(a[..., 3], b[..., 3])

    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    return (inter / (area_a + area_b - inter + 1e-6)).astype(np.float32)


def buffered_iou_batch(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    expand_ratio: float = 0.40,
    min_pad_px: float = 14.0,
) -> np.ndarray:
    """Computes Buffered-IoU (B-IoU) preventing IoU=0 loss on fast tiny airborne targets."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)
    ea = expand_boxes_xyxy(boxes_a, expand_ratio=expand_ratio, min_pad_px=min_pad_px)
    eb = expand_boxes_xyxy(boxes_b, expand_ratio=expand_ratio, min_pad_px=min_pad_px)
    return iou_batch(ea, eb)


def diou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Computes pairwise Distance-IoU (DIoU in [-1, 1]) for non-overlapping fast-motion rescue."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    iou = iou_batch(boxes_a, boxes_b)
    a = boxes_a[:, None, :].astype(np.float32)
    b = boxes_b[None, :, :].astype(np.float32)

    acx = 0.5 * (a[..., 0] + a[..., 2])
    acy = 0.5 * (a[..., 1] + a[..., 3])
    bcx = 0.5 * (b[..., 0] + b[..., 2])
    bcy = 0.5 * (b[..., 1] + b[..., 3])
    rho2 = (acx - bcx) ** 2 + (acy - bcy) ** 2

    enc_x1 = np.minimum(a[..., 0], b[..., 0])
    enc_y1 = np.minimum(a[..., 1], b[..., 1])
    enc_x2 = np.maximum(a[..., 2], b[..., 2])
    enc_y2 = np.maximum(a[..., 3], b[..., 3])
    c2 = np.maximum(1.0, (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2)
    return np.clip(iou - (rho2 / c2), -1.0, 1.0).astype(np.float32)


def center_dist_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Computes pairwise Euclidean center distances (pixels) of shape (len(a), len(b))."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)
    a = boxes_a[:, None, :].astype(np.float32)
    b = boxes_b[None, :, :].astype(np.float32)
    acx = 0.5 * (a[..., 0] + a[..., 2])
    acy = 0.5 * (a[..., 1] + a[..., 3])
    bcx = 0.5 * (b[..., 0] + b[..., 2])
    bcy = 0.5 * (b[..., 1] + b[..., 3])
    return np.hypot(acx - bcx, acy - bcy).astype(np.float32)


def solve_assignment(
    cost_matrix: np.ndarray, max_cost: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Solves linear assignment with `scipy.optimize.linear_sum_assignment` (fast, zero Cython)."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches: list[tuple[int, int]] = []
    unmatched_rows = set(range(n_rows))
    unmatched_cols = set(range(n_cols))

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= max_cost:
            matches.append((int(r), int(c)))
            unmatched_rows.discard(int(r))
            unmatched_cols.discard(int(c))

    return matches, sorted(unmatched_rows), sorted(unmatched_cols)
