import argparse
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.config import get_gt_path, get_video_path, load_dataset
from src.mot_io import group_by_id, read_mot
from src.utils import compute_sha256, load_json
from src.video import get_video_metadata


def validate_ground_truth(gt_path: Path, manifest: dict, frame_width: int, frame_height: int,
                          tolerance_px: float = 2.0) -> tuple[list[str], list[str], dict]:
    errors, warnings = [], []

    # 1. File must parse and every box must be a valid xyxy box (checked by Track)
    try:
        gt = read_mot(gt_path, is_gt=True)
    except ValueError as error:
        return [f"Cannot parse {gt_path}: {error}"], [], {}

    if not gt:
        return [f"{gt_path} has no boxes"], [], {}

    start_frame, end_frame = manifest["start_frame"], manifest["end_frame"]

    # 2. Frames inside the annotated segment
    outside = [t.frame_id for t in gt if not start_frame <= t.frame_id < end_frame]
    if outside:
        errors.append(f"{len(outside)} boxes outside segment [{start_frame}, {end_frame}), e.g. frame {outside[0]}")

    # 3. One box per (frame, id)
    duplicates = [key for key, count in Counter((t.frame_id, t.track_id) for t in gt).items() if count > 1]
    if duplicates:
        errors.append(f"{len(duplicates)} duplicated (frame, id) pairs, e.g. {duplicates[0]}")

    # 4. Boxes inside the image (a few pixels of tolerance)
    out_of_image = [t for t in gt if t.bbox[0] < -tolerance_px or t.bbox[1] < -tolerance_px
                    or t.bbox[2] > frame_width + tolerance_px or t.bbox[3] > frame_height + tolerance_px]
    if out_of_image:
        errors.append(f"{len(out_of_image)} boxes outside the {frame_width}x{frame_height} image")

    # 5. Things that are allowed but worth a second look
    heights = np.asarray([t.bbox[3] - t.bbox[1] for t in gt])
    tiny = int((heights < 10).sum())
    if tiny:
        warnings.append(f"{tiny} boxes smaller than 10 px high")

    identities = group_by_id(gt)
    single_frame_ids = [track_id for track_id, boxes in identities.items() if len(boxes) == 1]
    if single_frame_ids:
        warnings.append(f"{len(single_frame_ids)} IDs appear in a single frame: {single_frame_ids[:10]}")

    gaps = 0
    for boxes in identities.values():
        frames = [t.frame_id for t in boxes]
        gaps += sum(1 for a, b in zip(frames, frames[1:]) if b - a > 1)

    stats = {
        "num_boxes": len(gt),
        "num_ids": len(identities),
        "num_frames": end_frame - start_frame,
        "boxes_per_frame": round(len(gt) / (end_frame - start_frame), 2),
        "box_height_px_median": round(float(np.median(heights)), 1),
        "reappearances_after_gap": gaps,
    }
    return errors, warnings, stats


def main():
    parser = argparse.ArgumentParser(description="Validate ground-truth annotations in data/annotations")
    parser.add_argument("--videos", nargs="+", default=None)
    args = parser.parse_args()

    dataset = load_dataset()
    videos = args.videos or list(dataset["videos"])
    failed = False

    for video_name in videos:
        gt_path = get_gt_path(dataset, video_name)
        manifest_path = gt_path.parent / "manifest.json"

        if not gt_path.is_file() or not manifest_path.is_file():
            print(f"{video_name}: no ground truth yet ({gt_path})")
            continue

        manifest = load_json(manifest_path)
        metadata = get_video_metadata(get_video_path(dataset, video_name))
        errors, warnings, stats = validate_ground_truth(gt_path, manifest, metadata["width"], metadata["height"])

        if manifest.get("gt_sha256") and manifest["gt_sha256"] != compute_sha256(gt_path):
            errors.append("gt.txt changed after the manifest was written (sha256 mismatch)")

        status = "OK" if not errors else "FAILED"
        print(f"{video_name}: {status} {stats}")
        for message in errors:
            print(f"  ERROR   {message}")
        for message in warnings:
            print(f"  WARNING {message}")

        failed = failed or bool(errors)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
