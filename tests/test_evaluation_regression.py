# Regression tests for evaluation bugs found during the final audit (matching rule, ID-switch rate).
import numpy as np
import pytest

from src.association import assign_valid_pairs, match_boxes
from src.failure_analysis import analyze_failures
from src.schemas import Track


def test_assignment_never_trades_a_valid_match_for_an_invalid_one():

    # Raw-IoU Hungarian maximises 0.49 + 0.99 = 1.48 > 0.5 + 0.5 and keeps only one valid pair (0.49 < 0.5).
    # The correct rule keeps both valid pairs.
    ious = np.array([[0.50, 0.49],
                     [0.99, 0.50]])

    assert sorted(assign_valid_pairs(ious, 0.5)) == [(0, 0), (1, 1)]


def test_assignment_prefers_higher_iou_among_valid_pairs():

    ious = np.array([[0.9, 0.6],
                     [0.6, 0.55]])

    assert sorted(assign_valid_pairs(ious, 0.5)) == [(0, 0), (1, 1)]


def test_assignment_empty_and_all_invalid():

    assert assign_valid_pairs(np.zeros((0, 3)), 0.5) == []
    assert assign_valid_pairs(np.array([[0.1, 0.2]]), 0.5) == []


def test_match_boxes_uses_valid_only_rule():

    # A overlaps X with IoU exactly 0.5 and Y slightly less; B overlaps X almost fully and Y with 0.5
    a, b = (0.0, 0.0, 10.0, 10.0), (20.0, 0.0, 30.0, 10.0)
    assert match_boxes([a, b], [a, b], 0.5) == [(0, 0), (1, 1)]


def make_tracks() -> list[Track]:
    return [Track(frame_id=f, bbox=(10.0, 10.0, 50.0, 110.0), confidence=0.9, track_id=1) for f in range(1000)]


def gt_event(frame_id: int) -> dict:
    return {"source": "ground_truth", "gt_id": 1, "old_id": 1, "new_id": 2, "before_frame": frame_id - 1,
            "after_frame": frame_id, "gap_frames": 1, "before_bbox": [10.0, 10.0, 50.0, 110.0],
            "after_bbox": [10.0, 10.0, 50.0, 110.0], "before_confidence": 0.9}


def test_gt_switch_rate_uses_annotated_segment(tmp_path):

    # 6 ID switches inside a 600-frame annotated segment at 15 fps (0.667 min) = 9 per minute,
    # even though the tracked video is 1000 frames long (the old code divided by the whole video: 5.4 / min)
    result = analyze_failures(make_tracks(), tmp_path / "unused.mp4", fps=15, track_buffer=30,
                              output_dir=tmp_path, duration_min=600 / 15 / 60,
                              gt_events=[gt_event(f) for f in range(100, 160, 10)], max_images=0)

    assert result["num_events"] == 6
    assert result["events_per_min"] == pytest.approx(9.0)
    assert result["duration_min"] == pytest.approx(0.6667, abs=1e-4)


def test_duration_must_be_positive(tmp_path):

    with pytest.raises(ValueError):
        analyze_failures(make_tracks(), tmp_path / "unused.mp4", fps=15, track_buffer=30,
                         output_dir=tmp_path, duration_min=0, gt_events=[], max_images=0)
