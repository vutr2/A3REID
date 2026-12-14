import argparse
import hashlib
import json
import math
import sys

from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.video import (
    VALID_EXTENSIONS,
    get_video_metadata,
    validate_data,
    extract_frame
)

def sample_frame_indices(frame_count: int, num_samples: int = 8) -> list[int]:
    if frame_count <= 0 or num_samples <= 0:
        raise ValueError(f"Number of samples must be larger than 0")
    S = min(frame_count, num_samples)

    if S == 1:
        return [0]

    indices = []
    for i in range(S):
        indices.append(round(i * (frame_count - 1) / (S - 1)))

    return indices
    

def create_contact_sheet(frames: dict[int, np.ndarray], columns: int = 4, tile_width: int = 320, tile_height: int = 180) -> np.ndarray:
    # Validate frames
    if not frames:
        raise ValueError("Frames dictionary cannot be empty")

    # Validate dimensions
    if columns <= 0:
        raise ValueError("Columns must be greater than zero")

    if tile_width <= 0 or tile_height <= 0:
        raise ValueError("Tile dimensions must be greater than zero")

    # Validate individual frames
    for frame_id, frame in frames.items():

        if not isinstance(frame, np.ndarray):
            raise ValueError(f"Frame {frame_id} must be a NumPy array")

        if frame.size == 0:
            raise ValueError(f"Frame {frame_id} is empty")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Frame {frame_id} must have 3 color channels")

        if frame.dtype != np.uint8:
            raise ValueError(f"Frame {frame_id} must have uint8 data type")
    caption_height = 24

    rows = math.ceil(len(frames) / columns)
    canvas_width = columns * tile_width
    canvas_height = rows * (tile_height + caption_height)

    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

    for index, (frame_id, frame) in enumerate(sorted(frames.items())):
        row = index // columns
        col = index % columns

        x = col * tile_width
        y = row * (tile_height + caption_height)

        original_height, original_width = frame.shape[:2]

        scale = min(
            tile_width / original_width,
            tile_height / original_height
        )

        new_width = max(1, int(original_width * scale))
        new_height = max(1, int(original_height * scale))

        resized_frame = cv2.resize(
            frame, 
            (new_width, new_height),
            interpolation=(
                cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            )
        )

        offset_x = (tile_width - new_width) // 2
        offset_y = (tile_height - new_height) // 2

        start_x = x + offset_x 
        start_y = y + offset_y

        canvas[
            start_y:start_y + new_height,
            start_x:start_x + new_width
        ] = resized_frame

        cv2.putText(
            canvas,
            f"Frame {frame_id}",
            (x + 8, y + tile_height + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1, 
            cv2.LINE_AA 
        )

    return canvas


def compute_sha256(file_path: str | Path) -> str:
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    hasher = hashlib.sha256()

    chunk_size = 1024 * 1024

    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)

            if not chunk:
                break
            hasher.update(chunk)

    return hasher.hexdigest()


def save_json(data: dict, output_path: str | Path) -> None:
    path = Path(output_path)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding='utf-8') as file:
        json.dump(data, file, indent=4, ensure_ascii=False, allow_nan=False)
    



def analyze_video(video_path: str | Path, output_dir: str | Path, num_samples: int = 8) -> dict:
    path = Path(video_path)
    output_path = Path(output_dir)

    # Validate video
    if not validate_data(path):
        raise ValueError(f"Invalid video: {path}")

    metadata = get_video_metadata(path)

    # Sample and extract frames
    indices = sample_frame_indices(metadata["frame_count"], num_samples)
    frames = extract_frame(path, indices)

    if not frames:
        raise ValueError(f"Cannot extract any frame from video: {path}")

    # Save contact sheet
    output_path.mkdir(parents=True, exist_ok=True)
    sheet = create_contact_sheet(frames)
    sheet_path = output_path / f"{path.stem}_contact_sheet.jpg"

    if not cv2.imwrite(str(sheet_path), sheet):
        raise RuntimeError(f"Cannot save contact sheet: {sheet_path}")

    # Build report
    report = {
        **metadata,
        "sha256": compute_sha256(path),
        "sampled_frames": sorted(frames.keys()),
        "contact_sheet": sheet_path.name,
    }

    save_json(report, output_path / f"{path.stem}_analysis.json")

    return report


def main():
    parser = argparse.ArgumentParser(description="Analyze videos in the dataset")
    parser.add_argument("--video-dir", type=Path, default=PROJECT_ROOT / "data" / "videos")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "dataset_analysis")
    parser.add_argument("--num-samples", type=int, default=8)
    args = parser.parse_args()

    videos = sorted(
        video for video in args.video_dir.iterdir()
        if video.suffix.lower() in VALID_EXTENSIONS
    )

    if not videos:
        raise FileNotFoundError(f"No videos found in: {args.video_dir}")

    reports = []
    for video in videos:
        print(f"Analyzing: {video.name}")

        report = analyze_video(video, args.output_dir, args.num_samples)
        reports.append(report)

        print(f"  {report['width']}x{report['height']}, {report['fps']} fps, "
              f"{report['frame_count']} frames, {report['duration_sec']} s")

    summary = {
        "num_videos": len(reports),
        "total_frames": sum(report["frame_count"] for report in reports),
        "total_duration_sec": round(sum(report["duration_sec"] for report in reports), 2),
        "videos": reports,
    }

    save_json(summary, args.output_dir / "dataset_summary.json")
    print(f"\nSaved results to: {args.output_dir}")


if __name__ == "__main__":
    main()
