import numpy as np
import pytest

from src.association import iou, iou_matrix, match_boxes


def test_iou_identical():

    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_iou_half_overlap():

    # intersection 50, union 150
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_iou_no_overlap():

    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_matrix_matches_iou():

    a = [(0, 0, 10, 10), (5, 5, 15, 15)]
    b = [(0, 0, 10, 10), (20, 20, 30, 30), (5, 0, 15, 10)]
    matrix = iou_matrix(a, b)

    assert matrix.shape == (2, 3)
    for i, box_a in enumerate(a):
        for j, box_b in enumerate(b):
            assert matrix[i, j] == pytest.approx(iou(box_a, box_b))


def test_iou_matrix_empty():

    assert iou_matrix([], [(0, 0, 1, 1)]).shape == (0, 1)


def test_match_boxes_is_one_to_one():

    gt = [(0, 0, 10, 10), (100, 100, 110, 110)]
    pred = [(101, 101, 111, 111), (1, 1, 11, 11), (300, 300, 310, 310)]

    assert sorted(match_boxes(gt, pred, 0.5)) == [(0, 1), (1, 0)]


def test_match_boxes_threshold():

    assert match_boxes([(0, 0, 10, 10)], [(5, 0, 15, 10)], 0.5) == []

    with pytest.raises(ValueError):
        match_boxes([(0, 0, 10, 10)], [(0, 0, 10, 10)], 0.0)
