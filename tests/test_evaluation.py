import numpy as np
import pytest

from src.evaluation import compute_idf1, compute_reid_metrics, evaluate_detection, evaluate_tracking, summarize_tracks
from src.failure_analysis import find_probable_id_switches
from src.schemas import Track


def box(x: float) -> tuple[float, float, float, float]:
    return (x, 100.0, x + 40.0, 200.0)


def trajectory(track_id: int, frames: range, x0: float = 100.0) -> list[Track]:
    return [Track(frame_id=f, bbox=box(x0 + 2 * f), confidence=0.9, track_id=track_id) for f in frames]


def test_perfect_tracking():

    gt = trajectory(1, range(10)) + trajectory(2, range(10), x0=400)
    pred = trajectory(7, range(10)) + trajectory(8, range(10), x0=400)

    result = evaluate_tracking(gt, pred, fps=10)

    assert result["mota"] == 1.0
    assert result["idf1"] == 1.0
    assert result["id_switches"] == 0
    assert result["num_pred_ids"] == 2


def test_one_id_switch():

    gt = trajectory(1, range(10))
    pred = trajectory(5, range(5)) + trajectory(6, range(5, 10))

    result = evaluate_tracking(gt, pred, fps=10)

    assert result["id_switches"] == 1
    assert result["id_switch_events"][0]["frame_id"] == 5
    assert result["mota"] == pytest.approx(1 - 1 / 10)
    # best single pred id covers 5 of 10 frames
    assert result["idf1"] == pytest.approx(0.5)
    assert result["id_switches_per_min"] == pytest.approx(1 / (10 / 10 / 60), rel=1e-3)


def test_missed_and_false_boxes():

    gt = trajectory(1, range(4))
    pred = trajectory(3, range(2)) + [Track(frame_id=0, bbox=(500.0, 500.0, 540.0, 600.0), confidence=0.5, track_id=9)]

    result = evaluate_tracking(gt, pred, fps=10)

    assert result["fn"] == 2
    assert result["fp"] == 1
    assert result["mota"] == pytest.approx(1 - 3 / 4)


def test_fragmentation_counted():

    gt = trajectory(1, range(6))
    pred = trajectory(2, range(2)) + trajectory(2, range(4, 6))

    assert evaluate_tracking(gt, pred, fps=10)["fragmentations"] == 1


def test_detection_precision_recall():

    gt = trajectory(1, range(4))
    pred = trajectory(1, range(2)) + [Track(frame_id=0, bbox=(500.0, 500.0, 540.0, 600.0), confidence=0.5, track_id=2)]

    result = evaluate_detection(gt, pred)

    assert result["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["recall"] == pytest.approx(0.5)


def test_idf1_empty_prediction():

    assert compute_idf1(trajectory(1, range(3)), [])["idf1"] == 0.0


def test_summarize_tracks_counts_interior_births():

    # ID 2 starts in the middle of a 1000x1000 image after the warm-up second -> interior birth
    tracks = trajectory(1, range(0, 30)) + trajectory(2, range(15, 30), x0=300)
    stats = summarize_tracks(tracks, fps=10, num_frames=30, frame_width=1000, frame_height=1000)

    assert stats["num_ids"] == 2
    assert stats["interior_births"] == 1


def test_probable_id_switch_found():

    # ID 1 disappears at frame 9, ID 2 appears at the same place at frame 12
    tracks = trajectory(1, range(0, 10)) + trajectory(2, range(12, 20))
    events = find_probable_id_switches(tracks, fps=10)

    assert len(events) == 1
    assert (events[0]["old_id"], events[0]["new_id"], events[0]["gap_frames"]) == (1, 2, 3)


def test_far_new_id_is_not_a_switch():

    tracks = trajectory(1, range(0, 10)) + trajectory(2, range(12, 20), x0=800)

    assert find_probable_id_switches(tracks, fps=10) == []


def test_reid_metrics():

    query = np.array([[1.0, 0.0], [0.0, 1.0]])
    gallery = np.array([[0.9, 0.1], [0.1, 0.9], [0.7, 0.7]])

    result = compute_reid_metrics(query, np.array([1, 2]), gallery, np.array([1, 2, 3]))

    assert result["rank1"] == 1.0
    assert result["mAP"] == 1.0
