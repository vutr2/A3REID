import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.config import get_video_path, load_dataset
from src.mot_io import group_by_frame, read_mot
from src.video import get_video_metadata, iter_frame
from src.visualization import draw_tracks


def label(frame: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(frame, text, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


def make_side_by_side(video_path: Path, runs: dict[str, Path], start_sec: float, duration_sec: float,
                      width: int, output_path: Path) -> Path:
    metadata = get_video_metadata(video_path)
    start = int(start_sec * metadata["fps"])
    end = min(start + int(duration_sec * metadata["fps"]), metadata["frame_count"])
    tracks = {name: group_by_frame(read_mot(path)) for name, path in runs.items()}

    # Number of distinct IDs created up to each frame (shown on the video)
    ids_so_far = {}
    for name, by_frame in tracks.items():
        seen, counts = set(), {}
        for frame_id in range(end):
            seen.update(t.track_id for t in by_frame.get(frame_id, []))
            counts[frame_id] = len(seen)
        ids_so_far[name] = counts

    tile_width = width // len(runs)
    tile_height = int(metadata["height"] * tile_width / metadata["width"])
    raw_path = output_path.with_suffix(".raw.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), metadata["fps"],
                             (tile_width * len(runs), tile_height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {raw_path}")

    try:
        for frame_id, frame in iter_frame(video_path):
            if frame_id < start:
                continue
            if frame_id >= end:
                break

            tiles = []
            for name, by_frame in tracks.items():
                boxes = by_frame.get(frame_id, [])
                text = f"{name}  frame {frame_id}  IDs so far: {ids_so_far[name][frame_id]}"
                tile = cv2.resize(draw_tracks(frame, boxes), (tile_width, tile_height), interpolation=cv2.INTER_AREA)
                tiles.append(label(tile, text))
            writer.write(np.hstack(tiles))
    finally:
        writer.release()

    # Re-encode to H.264 so the file plays in browsers / GitHub; keep the raw file if ffmpeg is missing
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_path), "-c:v", "libx264", "-crf", "26",
                        "-preset", "medium", "-pix_fmt", "yuv420p", str(output_path)], check=True)
        raw_path.unlink()
    else:
        raw_path.replace(output_path)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Side-by-side demo video: baseline vs improved tracking")
    parser.add_argument("--video", required=True)
    parser.add_argument("--configs", nargs="+", default=["baseline", "improved"])
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=20.0)
    parser.add_argument("--width", type=int, default=1920)
    # Videos are not committed (private CCTV data): the demo is written to results/demo and shared separately
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "demo")
    args = parser.parse_args()

    dataset = load_dataset()
    runs = {config: PROJECT_ROOT / "results" / config / args.video / "tracks.txt" for config in args.configs}

    for path in runs.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing tracks: {path}, run scripts/run_inference.py first")

    output = make_side_by_side(get_video_path(dataset, args.video), runs, args.start_sec, args.duration_sec,
                               args.width, args.output_dir / f"{args.video}_{'_vs_'.join(args.configs)}.mp4")
    print(f"Saved demo to: {output}")


if __name__ == "__main__":
    main()
