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


def random_scene(seed: int, num_people: int = 8, num_frames: int = 60) -> tuple[list[Track], list[Track]]:
    # GT: people walking in straight lines. Prediction: noisy boxes, missed boxes, false boxes and ID changes.
    rng = np.random.default_rng(seed)
    gt, pred = [], []
    next_pred_id = 100

    for person in range(1, num_people + 1):
        x, y = rng.uniform(0, 800), rng.uniform(0, 400)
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

            noise = rng.normal(0, 4, size=4)
            noisy = (box[0] + noise[0], box[1] + noise[1], box[2] + noise[2] + 8, box[3] + noise[3] + 8)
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

    summary = mm.metrics.create().compute(accumulator, metrics=["mota", "idf1", "num_switches", "num_false_positives", "num_misses"])
    return summary.iloc[0].to_dict()


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_matches_motmetrics(seed):

    gt, pred = random_scene(seed)
    ours = evaluate_tracking(gt, pred, fps=10, frame_ids=range(60))
    reference = motmetrics_summary(gt, pred, 60)

    assert ours["fp"] == reference["num_false_positives"]
    assert ours["fn"] == reference["num_misses"]
    assert ours["id_switches"] == reference["num_switches"]
    assert ours["mota"] == pytest.approx(reference["mota"], abs=1e-4)
    assert ours["idf1"] == pytest.approx(reference["idf1"], abs=1e-4)
