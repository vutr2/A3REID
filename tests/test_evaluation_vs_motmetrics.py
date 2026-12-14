# Cross-check of src/evaluation.py against py-motmetrics (reference implementation, see docs/references.md T2).
# Skipped when motmetrics is not installed.
import numpy as np
import pytest

from src.evaluation import evaluate_tracking
from src.mot_io import group_by_frame
from src.schemas import Track

# motmetrics 1.4.0 (latest on PyPI) still calls np.asfarray, removed in NumPy 2.0
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)

mm = pytest.importorskip("motmetrics")


def random_scene(seed: int, num_people: int = 8, num_frames: int = 60, width: float = 800,
                 height: float = 400, noise_px: float = 4) -> tuple[list[Track], list[Track]]:
    # GT: people walking in straight lines. Prediction: noisy boxes, missed boxes, false boxes and ID changes.
    rng = np.random.default_rng(seed)
    gt, pred = [], []
    next_pred_id = 100

    for person in range(1, num_people + 1):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        vx, vy = rng.uniform(-6, 6), rng.uniform(-3, 3)
        pred_id = next_pred_id
        next_pred_id += 1

        for frame in range(num_frames):
            box = (x + vx * frame, y + vy * frame, x + vx * frame + 40, y + vy * frame + 100)
            gt.append(Track(frame_id=frame, bbox=box, confidence=1.0, track_id=person))

            if rng.random() < 0.1:          # missed detection
                continue
            if rng.random() < 0.03:         # tracker gives a new ID
                pred_id = next_pred_id
                next_pred_id += 1

            noise = rng.normal(0, noise_px, size=4)
            x1, y1 = box[0] + noise[0], box[1] + noise[1]
            noisy = (x1, y1, max(box[2] + noise[2] + 8, x1 + 10), max(box[3] + noise[3] + 8, y1 + 20))
            pred.append(Track(frame_id=frame, bbox=noisy, confidence=0.9, track_id=pred_id))

    for frame in range(num_frames):          # false positives
        if rng.random() < 0.3:
            x, y = rng.uniform(0, 900), rng.uniform(0, 500)
            pred.append(Track(frame_id=frame, bbox=(x, y, x + 40, y + 100), confidence=0.5, track_id=999))

    return gt, pred


def motmetrics_summary(gt: list[Track], pred: list[Track], num_frames: int) -> dict:
    accumulator = mm.MOTAccumulator(auto_id=True)
    gt_frames, pred_frames = group_by_frame(gt), group_by_frame(pred)

    def xywh(tracks):
        return np.array([[t.bbox[0], t.bbox[1], t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1]] for t in tracks]).reshape(-1, 4)

    for frame in range(num_frames):
        g, p = gt_frames.get(frame, []), pred_frames.get(frame, [])
        distances = mm.distances.iou_matrix(xywh(g), xywh(p), max_iou=0.5)
        accumulator.update([t.track_id for t in g], [t.track_id for t in p], distances)

    names = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "num_fragmentations",
             "precision", "recall", "mostly_tracked", "mostly_lost"]
    return mm.metrics.create().compute(accumulator, metrics=names).iloc[0].to_dict()


def assert_same(ours: dict, reference: dict) -> None:
    assert ours["fp"] == reference["num_false_positives"]
    assert ours["fn"] == reference["num_misses"]
    assert ours["id_switches"] == reference["num_switches"]
    assert ours["fragmentations"] == reference["num_fragmentations"]
    assert ours["mostly_tracked"] == reference["mostly_tracked"]
    assert ours["mostly_lost"] == reference["mostly_lost"]
    assert ours["mota"] == pytest.approx(reference["mota"], abs=1e-4)
    assert ours["idf1"] == pytest.approx(reference["idf1"], abs=1e-4)
    assert ours["precision"] == pytest.approx(reference["precision"], abs=1e-4)
    assert ours["recall"] == pytest.approx(reference["recall"], abs=1e-4)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_matches_motmetrics(seed):

    gt, pred = random_scene(seed)
    assert_same(evaluate_tracking(gt, pred, fps=10, frame_ids=range(60)), motmetrics_summary(gt, pred, 60))


@pytest.mark.parametrize("seed", range(4, 16))
def test_matches_motmetrics_more_seeds(seed):

    gt, pred = random_scene(seed, num_people=12)
    assert_same(evaluate_tracking(gt, pred, fps=10, frame_ids=range(60)), motmetrics_summary(gt, pred, 60))


@pytest.mark.parametrize("seed", range(10))
def test_frame_assignment_is_optimal_in_crowds(seed):

    # Crowded scenes have exact ties (equal-size GT boxes containing the same prediction give identical IoUs),
    # and scipy / lap break ties differently, so whole-sequence counts may legitimately differ there.
    # Instead check every frame: only valid pairs (IoU >= 0.5), maximum number of matches, and minimum total
    # distance, compared with a fresh motmetrics accumulator for that frame alone.
    from src.association import assign_valid_pairs, iou_matrix

    gt, pred = random_scene(seed, num_people=25, num_frames=40, width=250, height=120, noise_px=12)
    gt_frames, pred_frames = group_by_frame(gt), group_by_frame(pred)

    for frame in range(40):
        g, p = gt_frames.get(frame, []), pred_frames.get(frame, [])
        ious = iou_matrix([t.bbox for t in g], [t.bbox for t in p])
        ours = assign_valid_pairs(ious, 0.5)

        accumulator = mm.MOTAccumulator(auto_id=True)
        xywh = lambda ts: np.array([[t.bbox[0], t.bbox[1], t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1]] for t in ts]).reshape(-1, 4)
        accumulator.update([t.track_id for t in g], [t.track_id for t in p], mm.distances.iou_matrix(xywh(g), xywh(p), max_iou=0.5))
        events = accumulator.mot_events
        reference = events[events.Type == "MATCH"]

        assert all(ious[i, j] >= 0.5 for i, j in ours)
        assert len(ours) == len(reference)
        assert sum(1 - ious[i, j] for i, j in ours) == pytest.approx(float(reference.D.sum()), abs=1e-9)
