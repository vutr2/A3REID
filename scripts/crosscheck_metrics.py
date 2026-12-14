import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.config import get_gt_path, load_dataset
from src.evaluation import compute_reid_metrics, evaluate_detection, evaluate_tracking, load_ground_truth
from src.mot_io import group_by_frame, read_mot
from src.utils import load_json, now_iso, save_json

# Re-computes every saved tracking metric with py-motmetrics (reference implementation, docs/references.md T2)
# on the real ground truth, and the ReID metrics with an independent brute-force implementation.


def import_motmetrics():
    # motmetrics 1.4.0 (latest on PyPI) still calls np.asfarray, removed in NumPy 2.0
    if not hasattr(np, "asfarray"):
        np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)
    import motmetrics

    return motmetrics


def motmetrics_summary(mm, gt: list, pred: list, frame_ids: list[int], iou_threshold: float) -> dict:
    def xywh(tracks):
        return np.array([[t.bbox[0], t.bbox[1], t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1]] for t in tracks]).reshape(-1, 4)

    accumulator = mm.MOTAccumulator(auto_id=True)
    gt_frames, pred_frames = group_by_frame(gt), group_by_frame(pred)

    for frame_id in frame_ids:
        g, p = gt_frames.get(frame_id, []), pred_frames.get(frame_id, [])
        distances = mm.distances.iou_matrix(xywh(g), xywh(p), max_iou=1 - iou_threshold)
        accumulator.update([t.track_id for t in g], [t.track_id for t in p], distances)

    names = ["mota", "idf1", "idp", "idr", "num_switches", "num_fragmentations", "num_false_positives",
             "num_misses", "precision", "recall", "mostly_tracked", "mostly_lost"]
    row = mm.metrics.create().compute(accumulator, metrics=names).iloc[0]
    return {name: float(row[name]) for name in names}


def brute_force_reid(features: np.ndarray, ids: np.ndarray, groups: np.ndarray) -> dict:
    # Independent, loop-based Rank-1 / mAP (no shared code with src/evaluation.compute_reid_metrics)
    normed = features / np.linalg.norm(features, axis=1, keepdims=True)
    rank1, aps = [], []

    for q in range(len(normed)):
        candidates = [g for g in range(len(normed)) if not (ids[g] == ids[q] and groups[g] == groups[q])]
        scored = sorted(candidates, key=lambda g: -float(normed[q] @ normed[g]))
        relevant = [ids[g] == ids[q] for g in scored]
        if not any(relevant):
            continue
        rank1.append(relevant[0])
        hits, precisions = 0, []
        for rank, is_relevant in enumerate(relevant, start=1):
            if is_relevant:
                hits += 1
                precisions.append(hits / rank)
        aps.append(sum(precisions) / len(precisions))

    return {"rank1": float(np.mean(rank1)), "mAP": float(np.mean(aps)), "num_queries": len(aps)}


def check_tracking(mm, run_dir: Path, gt_path: Path, iou_threshold: float) -> dict:
    gt, frame_ids = load_ground_truth(gt_path)
    frame_set = set(frame_ids)
    pred = [t for t in read_mot(run_dir / "tracks.txt") if t.frame_id in frame_set]
    fps = load_json(run_dir / "run.json")["video_metadata"]["fps"]

    ours = evaluate_tracking(gt, pred, fps=fps, iou_threshold=iou_threshold, frame_ids=frame_ids)
    detection = evaluate_detection(gt, pred, iou_threshold=iou_threshold, frame_ids=frame_ids)
    reference = motmetrics_summary(mm, gt, pred, frame_ids, iou_threshold)

    pairs = {
        "mota": (ours["mota"], reference["mota"]),
        "idf1": (ours["idf1"], reference["idf1"]),
        "idp": (ours["idp"], reference["idp"]),
        "idr": (ours["idr"], reference["idr"]),
        "id_switches": (ours["id_switches"], reference["num_switches"]),
        "fragmentations": (ours["fragmentations"], reference["num_fragmentations"]),
        "fp": (ours["fp"], reference["num_false_positives"]),
        "fn": (ours["fn"], reference["num_misses"]),
        "precision": (ours["precision"], reference["precision"]),
        "recall": (ours["recall"], reference["recall"]),
        "mostly_tracked": (ours["mostly_tracked"], reference["mostly_tracked"]),
        "mostly_lost": (ours["mostly_lost"], reference["mostly_lost"]),
        # per-frame detection matching (no ID continuity) must find the same TP count as CLEAR MOT matching
        "detection_precision": (detection["precision"], reference["precision"]),
        "detection_recall": (detection["recall"], reference["recall"]),
    }

    # Our values are rounded to 4 decimals in the JSON
    rows = {name: {"ours": a, "motmetrics": round(b, 6), "match": abs(a - b) <= 6e-5}
            for name, (a, b) in pairs.items()}

    saved_path = run_dir / "evaluation.json"
    saved = load_json(saved_path)["tracking"] if saved_path.is_file() else None
    stale = {}
    if saved is not None:
        for name in ["mota", "idf1", "id_switches", "fragmentations", "fp", "fn", "precision", "recall"]:
            if saved.get(name) != ours[name]:
                stale[name] = {"saved": saved.get(name), "recomputed": ours[name]}

    return {"run": str(run_dir.relative_to(PROJECT_ROOT)), "all_match": all(r["match"] for r in rows.values()),
            "metrics": rows, "saved_evaluation_differs": stale}


def main():
    parser = argparse.ArgumentParser(description="Cross-check evaluation metrics against reference implementations")
    parser.add_argument("--runs", nargs="+", default=["results/baseline", "results/improved"])
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "audit" / "metrics_crosscheck.json")
    args = parser.parse_args()

    mm = import_motmetrics()
    dataset = load_dataset()
    report = {"created_at": now_iso(), "reference": f"py-motmetrics {mm.__version__}",
              "iou_threshold": args.iou_threshold, "tracking": [], "reid": []}

    for runs_dir in args.runs:
        for video_name in dataset["videos"]:
            run_dir = (PROJECT_ROOT / runs_dir / video_name).resolve()
            gt_path = get_gt_path(dataset, video_name)
            if not (run_dir / "tracks.txt").is_file() or load_ground_truth(gt_path) is None:
                continue

            result = check_tracking(mm, run_dir, gt_path, args.iou_threshold)
            report["tracking"].append(result)
            mismatches = [name for name, row in result["metrics"].items() if not row["match"]]
            print(f"{result['run']}: {'ALL MATCH' if not mismatches else 'MISMATCH ' + str(mismatches)}"
                  + (f"  (saved evaluation.json differs: {result['saved_evaluation_differs']})"
                     if result["saved_evaluation_differs"] else ""))

    # ReID metric code vs an independent implementation on random embeddings (no model needed)
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 15, size=120)
    groups = rng.integers(0, 4, size=120)
    features = rng.normal(size=(120, 32)) + 2.0 * np.eye(15, 32)[ids]
    ours = compute_reid_metrics(features.copy(), ids, features.copy(), ids, query_groups=groups, gallery_groups=groups)
    reference = brute_force_reid(features, ids, groups)
    reid_match = abs(ours["rank1"] - reference["rank1"]) < 1e-4 and abs(ours["mAP"] - reference["mAP"]) < 1e-4
    report["reid"].append({"ours": ours, "brute_force": reference, "match": reid_match})
    print(f"ReID metrics vs brute force: {'MATCH' if reid_match else 'MISMATCH'} "
          f"(rank1 {ours['rank1']} / {reference['rank1']:.4f}, mAP {ours['mAP']} / {reference['mAP']:.4f})")

    save_json(report, args.output)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
