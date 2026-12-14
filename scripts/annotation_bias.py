import argparse
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.association import iou_matrix
from src.config import get_gt_path, load_dataset
from src.evaluation import evaluate_tracking, load_ground_truth
from src.mot_io import group_by_frame, parse_mot_line, read_mot
from src.utils import load_json, now_iso, save_json

# Measures how close the corrected ground truth is to the pre-annotations it was made from
# (pre-annotations come from configs/improved.yaml, so a GT that is barely edited favours that config).


def read_preannotations(zip_path: Path, start_frame: int) -> list:
    text = zipfile.ZipFile(zip_path).read("gt/gt.txt").decode("utf-8")
    tracks = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            track = parse_mot_line(line, line_number, is_gt=True)
            if track is not None:
                # pre-annotation frames are relative to the segment start
                tracks.append(type(track)(frame_id=track.frame_id + start_frame, bbox=track.bbox,
                                          confidence=track.confidence, track_id=track.track_id))
    return tracks


def main():
    parser = argparse.ArgumentParser(description="Quantify how much the GT was edited from the pre-annotations")
    parser.add_argument("--preannotations-dir", type=Path, default=PROJECT_ROOT / "data" / "preannotations" / "preannotation")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "audit" / "annotation_bias.json")
    args = parser.parse_args()

    dataset = load_dataset()
    report = {"created_at": now_iso(), "videos": {}}

    for video_name in dataset["videos"]:
        gt_path = get_gt_path(dataset, video_name)
        folder = args.preannotations_dir / video_name
        ground_truth = load_ground_truth(gt_path)
        if ground_truth is None or not (folder / "preannotations_mot.zip").is_file():
            print(f"{video_name}: GT or pre-annotations missing, skipped")
            continue

        gt, frame_ids = ground_truth
        segment = load_json(folder / "segment.json")
        fps = segment["fps"]
        pre = read_preannotations(folder / "preannotations_mot.zip", segment["start_frame"])
        gt_frames, pre_frames = group_by_frame(gt), group_by_frame(pre)

        best_ious = []
        for frame_id in frame_ids:
            g, p = gt_frames.get(frame_id, []), pre_frames.get(frame_id, [])
            if g and p:
                best_ious.extend(iou_matrix([t.bbox for t in g], [t.bbox for t in p]).max(axis=1).tolist())
            else:
                best_ious.extend([0.0] * len(g))
        best_ious = np.asarray(best_ious)

        pre_vs_gt = evaluate_tracking(gt, pre, fps=fps, frame_ids=frame_ids)
        runs = {}
        for config in ["baseline", "improved"]:
            tracks_path = PROJECT_ROOT / "results" / config / video_name / "tracks.txt"
            if tracks_path.is_file():
                frame_set = set(frame_ids)
                pred = [t for t in read_mot(tracks_path) if t.frame_id in frame_set]
                scored = evaluate_tracking(pre, pred, fps=fps, frame_ids=frame_ids)
                runs[config] = {"idf1_vs_preannotation": scored["idf1"], "mota_vs_preannotation": scored["mota"]}

        report["videos"][video_name] = {
            "preannotation_config": segment["config"],
            "gt_boxes": len(gt), "preannotation_boxes": len(pre),
            "gt_ids": len({t.track_id for t in gt}), "preannotation_ids": len({t.track_id for t in pre}),
            "share_gt_boxes_unchanged_iou_ge_0.99": round(float((best_ious >= 0.99).mean()), 4),
            "median_best_iou_gt_to_preannotation": round(float(np.median(best_ious)), 4),
            "preannotation_scored_against_gt": {k: pre_vs_gt[k] for k in ["idf1", "mota", "id_switches", "fp", "fn"]},
            "runs_scored_against_preannotation": runs,
        }
        print(video_name, report["videos"][video_name])

    save_json(report, args.output)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
