import numpy as np
from scipy.optimize import linear_sum_assignment

from src.schemas import BBox, validate_box


def iou(box_a: BBox, box_b: BBox) -> float:
    validate_box(box_a)
    validate_box(box_b)

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    return float(intersection / (area_a + area_b - intersection))


def iou_matrix(boxes_a: list[BBox] | np.ndarray, boxes_b: list[BBox] | np.ndarray) -> np.ndarray:
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)

    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    # Broadcast every box of a against every box of b
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection

    return np.where(union > 0, intersection / np.maximum(union, 1e-12), 0.0)


def assign_valid_pairs(ious: np.ndarray, iou_threshold: float) -> list[tuple[int, int]]:
    # Pairs below the threshold are forbidden (not just dropped afterwards): a forbidden pair costs more than
    # any set of valid pairs, so the assignment first maximises the number of valid matches, then minimises
    # the total distance (1 - IoU). Same rule as CLEAR MOT / py-motmetrics. Running the Hungarian algorithm on
    # the raw IoU matrix and filtering afterwards can lose a valid match (found by the motmetrics cross-check).
    if ious.size == 0:
        return []

    valid = ious >= iou_threshold
    forbidden_cost = float(ious.size + 1)
    cost = np.where(valid, 1.0 - ious, forbidden_cost)
    rows, cols = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if valid[r, c]]


def match_boxes(boxes_a: list[BBox], boxes_b: list[BBox], iou_threshold: float = 0.5) -> list[tuple[int, int]]:
    # One-to-one matching between two box lists, only pairs with IoU >= threshold
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")

    return assign_valid_pairs(iou_matrix(boxes_a, boxes_b), iou_threshold)
