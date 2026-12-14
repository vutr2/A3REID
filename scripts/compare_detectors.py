import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.config import get_gt_path, get_video_path, load_dataset
from src.detector import PersonDetector
from src.evaluation import evaluate_detection, load_ground_truth
from src.schemas import Track
from src.utils import get_device, get_system_info, now_iso, resolve_path, save_json
from src.video import extract_frame, get_video_metadata

CANDIDATES = [
    {"name": "yolo11n_640", "model": "models/detection/yolo11n.pt", "imgsz": 640},
    {"name": "yolo26n_640", "model": "models/detection/yolo26n.pt", "imgsz": 640},
    {"name": "yolo26s_640", "model": "models/detection/yolo26s.pt", "imgsz": 640},
    {"name": "yolo26s_1280", "model": "models/detection/yolo26s.pt", "imgsz": 1280},
]
CONFIDENCE_LEVELS = [0.1, 0.25, 0.5]


def sample_frames(video_path: Path, frame_ids: list[int]) -> dict:
    frames = extract_frame(video_path, frame_ids)
    if not frames:
        raise ValueError(f"Cannot read frames from: {video_path}")
    return frames


def run_candidate(candidate: dict, frames: dict, device: str) -> tuple[dict[int, list], list[float]]:
    detector = PersonDetector(
        model_path=resolve_path(candidate["model"]),
        confidence=min(CONFIDENCE_LEVELS),
        imgsz=candidate["imgsz"],
        device=device,
    )

    # Warm-up so the first (slow) call does not count
    first = next(iter(frames.values()))
    for _ in range(3):
        detector.predict(first, 0)

    detections, times_ms = {}, []
    for frame_id, frame in sorted(frames.items()):
        start = time.perf_counter()
        detections[frame_id] = detector.predict(frame, frame_id)
        times_ms.append((time.perf_counter() - start) * 1000)

    return detections, times_ms


def main():
    parser = argparse.ArgumentParser(description="Compare candidate person detectors on sampled frames")
    parser.add_argument("--videos", nargs="+", default=None)
    parser.add_argument("--step", type=int, default=10, help="use every N-th frame")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "detector_comparison")
    args = parser.parse_args()

    dataset = load_dataset()
    device = get_device("auto")
    videos = args.videos or list(dataset["videos"])
    rows = []

    for video_name in videos:
        video_path = get_video_path(dataset, video_name)
        ground_truth = load_ground_truth(get_gt_path(dataset, video_name))

        # With GT, compare on annotated frames only; without GT, on every N-th frame of the video
        if ground_truth is not None:
            gt, gt_frames = ground_truth
            frame_ids = gt_frames[::max(1, args.step // 2)]
        else:
            gt = None
            frame_ids = list(range(0, get_video_metadata(video_path)["frame_count"], args.step))

        frames = sample_frames(video_path, frame_ids)
        print(f"{video_name}: {len(frames)} frames, GT={'yes' if gt is not None else 'no'}")

        for candidate in CANDIDATES:
            detections, times_ms = run_candidate(candidate, frames, device)
            all_boxes = [d for boxes in detections.values() for d in boxes]

            row = {
                "video": video_name,
                "detector": candidate["name"],
                "frames": len(frames),
                "latency_ms_mean": round(float(np.mean(times_ms)), 2),
                "latency_ms_p95": round(float(np.percentile(times_ms, 95)), 2),
            }

            for level in CONFIDENCE_LEVELS:
                kept = [d for d in all_boxes if d.confidence >= level]
                row[f"boxes_per_frame@{level}"] = round(len(kept) / len(frames), 2)

                if gt is not None:
                    pred = [Track(frame_id=d.frame_id, bbox=d.bbox, confidence=d.confidence, track_id=i + 1)
                            for i, d in enumerate(kept)]
                    metrics = evaluate_detection(gt, pred, iou_threshold=0.5, frame_ids=list(frames))
                    row[f"precision@{level}"] = metrics["precision"]
                    row[f"recall@{level}"] = metrics["recall"]
                    row[f"f1@{level}"] = metrics["f1"]

            heights = [d.bbox[3] - d.bbox[1] for d in all_boxes if d.confidence >= 0.25]
            row["box_height_px_median@0.25"] = round(float(np.median(heights)), 1) if heights else None
            rows.append(row)
            print(f"  {candidate['name']}: {row['latency_ms_mean']} ms/frame, "
                  f"{row['boxes_per_frame@0.25']} boxes/frame @0.25")

    save_json({"created_at": now_iso(), "device": device, "system": get_system_info(), "rows": rows},
              args.output_dir / "summary.json")
    print(f"Saved comparison to: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
