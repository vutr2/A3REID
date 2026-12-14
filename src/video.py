from pathlib import Path
from typing import Iterator
import cv2
import numpy as np

VALID_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

def get_video_metadata(video_path: str | Path) -> dict:
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find the file at: {path}")

    cap = cv2.VideoCapture(str(path))
    try: 
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0:
            raise ValueError(f"fps value is not allowed for video: {path}")

        duration = frame_count / fps
        size_bytes = path.stat().st_size
        size_mb = size_bytes / (1024 * 1024)

        metadata = {
            'filename': path.name, 
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "duration_sec": round(duration, 2),
            "size_mb": round(size_mb, 2), 
        }
        return metadata
    finally:
        cap.release()
def validate_data(video_path: str | Path) -> bool:
    path = Path(video_path)
    if not path.is_file() or path.suffix.lower() not in VALID_EXTENSIONS:
        return False
    try: 
        meta = get_video_metadata(path)
    except (FileNotFoundError, ValueError):
        return False

    if meta["width"] <= 0 or meta["height"] <= 0 or meta["frame_count"] <= 0:
        return False

    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        return ok and frame is not None and frame.size > 0
    finally:
        cap.release()

def iter_frame(video_path: str | Path) -> Iterator[tuple[int, np.ndarray]]:
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find video at {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open file video: {path}")
        frame_id = 0
        while True:
            success, frame = cap.read()
            if not success:
                break
            yield frame_id, frame
            frame_id += 1
    finally:
        cap.release()

def extract_frame(video_path: str | Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    requested_indices = set(frame_indices)

    if not requested_indices:
        return {}
    extracted_frame: dict[int, np.ndarray] = {}

    for frame_id, frame in iter_frame(video_path):
        if frame_id in requested_indices:
            extracted_frame[frame_id] = frame

            if len(extracted_frame) == len(requested_indices):
                break
    return extracted_frame
