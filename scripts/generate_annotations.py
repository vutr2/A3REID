import argparse
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from src.config import get_video_path, load_config, load_dataset
from src.mot_io import filter_frames, read_mot
from src.pipeline import run_pipeline
from src.schemas import xyxy_to_xywh
from src.utils import compute_sha256, now_iso, save_json
from src.video import get_video_metadata, iter_frame

# Pre-annotations = tracker output converted to CVAT "MOT 1.1" format. A human then corrects every box and
# every ID in CVAT; they are NOT ground truth until corrected (see docs/report.md, section Ground truth).


def export_images(video_path: Path, start_frame: int, end_frame: int, images_dir: Path) -> int:
    images_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for frame_id, frame in iter_frame(video_path):
        if frame_id < start_frame:
            continue
        if frame_id >= end_frame:
            break

        # Names sort in frame order, so CVAT frame k (MOT frame k + 1) = video frame start_frame + k
        if not cv2.imwrite(str(images_dir / f"frame_{frame_id:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"Cannot write frame {frame_id}")
        count += 1

    return count


def write_cvat_mot_zip(tracks: list, start_frame: int, output_path: Path) -> None:
    lines = []
    for track in sorted(tracks, key=lambda t: (t.frame_id, t.track_id)):
        x, y, w, h = xyxy_to_xywh(track.bbox)
        # frame_id, track_id, x, y, w, h, not_ignored, class_id (line in labels.txt), visibility
        lines.append(f"{track.frame_id - start_frame + 1},{track.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,1,1.0")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("gt/gt.txt", "\n".join(lines) + "\n")
        archive.writestr("gt/labels.txt", "person\n")


def main():
    parser = argparse.ArgumentParser(description="Create CVAT pre-annotations for a video segment")
    parser.add_argument("--video", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, required=True, help="exclusive")
    parser.add_argument("--config", default="configs/improved.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    dataset = load_dataset()
    video_path = get_video_path(dataset, args.video)
    metadata = get_video_metadata(video_path)

    if not 0 <= args.start < args.end <= metadata["frame_count"]:
        raise ValueError(f"Segment must satisfy 0 <= start < end <= {metadata['frame_count']}, got {args.start}, {args.end}")

    output_dir = args.output_dir or PROJECT_ROOT / "data" / "preannotations" / args.video
    shutil.rmtree(output_dir, ignore_errors=True)

    # Track from frame 0 so the tracker is already warmed up when the segment starts
    config = load_config(args.config)
    run_pipeline(video_path, config, output_dir / "run", max_frames=args.end)
    tracks = filter_frames(read_mot(output_dir / "run" / "tracks.txt"), args.start, args.end)

    num_images = export_images(video_path, args.start, args.end, output_dir / "images")
    write_cvat_mot_zip(tracks, args.start, output_dir / "preannotations_mot.zip")
    shutil.make_archive(str(output_dir / "images"), "zip", output_dir / "images")

    save_json({
        "video": args.video,
        "video_sha256": compute_sha256(video_path),
        "start_frame": args.start,
        "end_frame": args.end,
        "num_images": num_images,
        "fps": metadata["fps"],
        "config": config["name"],
        "num_preannotated_boxes": len(tracks),
        "num_preannotated_ids": len({t.track_id for t in tracks}),
        "created_at": now_iso(),
    }, output_dir / "segment.json")

    print(f"Images:          {output_dir / 'images.zip'} ({num_images} frames)")
    print(f"Pre-annotations: {output_dir / 'preannotations_mot.zip'} ({len(tracks)} boxes)")
    print("Next: create a CVAT task from images.zip, upload annotations as 'MOT 1.1', correct, export as 'MOT 1.1',")
    print(f"      then run: python scripts/prepare_ground_truth.py --video {args.video} --export <export.zip>")


if __name__ == "__main__":
    main()
