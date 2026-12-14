from pathlib import Path

import cv2
import numpy as np

from src.mot_io import group_by_frame
from src.schemas import BBox, Track
from src.video import get_video_metadata, iter_frame


def id_color(track_id: int) -> tuple[int, int, int]:
    # Same ID -> same color in every frame and every video, so switches are easy to see
    rng = np.random.default_rng(track_id * 7919)
    return tuple(int(c) for c in rng.integers(60, 256, size=3))


def draw_tracks(frame: np.ndarray, tracks: list[Track], highlight_ids: set[int] | None = None) -> np.ndarray:
    canvas = frame.copy()

    for track in tracks:
        x1, y1, x2, y2 = (int(round(v)) for v in track.bbox)
        color = id_color(track.track_id)
        thickness = 4 if highlight_ids and track.track_id in highlight_ids else 2

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f"ID {track.track_id}"
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, max(y1 - text_height - 6, 0)), (x1 + text_width + 4, y1), color, -1)
        cv2.putText(canvas, label, (x1 + 2, max(y1 - 4, text_height)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    return canvas


def blur_heads(frame: np.ndarray, bboxes: list, head_share: float = 0.45) -> np.ndarray:
    # Anonymise people before an image leaves the machine: strong blur over the top part of every person box
    blurred = frame.copy()
    height, width = frame.shape[:2]

    for x1, y1, x2, y2 in bboxes:
        top = int(max(y1 - 0.05 * (y2 - y1), 0))
        bottom = int(min(y1 + head_share * (y2 - y1), height))
        left, right = int(max(x1, 0)), int(min(x2, width))
        if bottom - top < 2 or right - left < 2:
            continue

        region = blurred[top:bottom, left:right]
        small = cv2.resize(region, (max(1, (right - left) // 14), max(1, (bottom - top) // 14)), interpolation=cv2.INTER_AREA)
        blurred[top:bottom, left:right] = cv2.GaussianBlur(
            cv2.resize(small, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR), (0, 0), 6)

    return blurred


def crop_around(frame: np.ndarray, bbox: BBox, scale: float = 3.0, size: tuple[int, int] = (360, 360)) -> np.ndarray:
    # Crop a region around the box (with context) and resize it to a fixed tile
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * scale / 2

    left = int(max(center_x - half, 0))
    top = int(max(center_y - half, 0))
    right = int(min(center_x + half, width))
    bottom = int(min(center_y + half, height))

    return cv2.resize(frame[top:bottom, left:right], size, interpolation=cv2.INTER_AREA)


def add_caption(image: np.ndarray, text: str) -> np.ndarray:
    caption = np.zeros((28, image.shape[1], 3), dtype=np.uint8)
    cv2.putText(caption, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([image, caption])


def save_event_image(frames: dict[int, np.ndarray], tracks_by_frame: dict[int, list[Track]], event: dict,
                     output_path: str | Path, crop_scale: float = 2.0) -> Path:
    # Side by side: last frame of the old ID | first frame of the new ID, cropped around the person
    before_frame = event["before_frame"]
    after_frame = event["after_frame"]
    ids = {event["old_id"], event["new_id"]}

    # Both tiles use the same crop region (union of the two boxes) so they can be compared directly
    before, after = event["before_bbox"], event["after_bbox"]
    region = (min(before[0], after[0]), min(before[1], after[1]), max(before[2], after[2]), max(before[3], after[3]))

    tiles = []
    for frame_id, label in [
        (before_frame, f"frame {before_frame}: ID {event['old_id']}"),
        (after_frame, f"frame {after_frame}: ID {event['new_id']}"),
    ]:
        drawn = draw_tracks(frames[frame_id], tracks_by_frame.get(frame_id, []), highlight_ids=ids)
        tiles.append(add_caption(crop_around(drawn, region, scale=crop_scale), label))

    title = np.zeros((30, tiles[0].shape[1] * 2, 3), dtype=np.uint8)
    cv2.putText(title, f"{event.get('cause', '')}  gap={event['gap_frames']} frames", (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

    image = np.vstack([title, np.hstack(tiles)])
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Cannot save image: {path}")
    return path


def write_tracking_video(video_path: str | Path, tracks: list[Track], output_path: str | Path,
                         start_frame: int = 0, end_frame: int | None = None) -> Path:
    metadata = get_video_metadata(video_path)
    end_frame = end_frame if end_frame is not None else metadata["frame_count"]
    tracks_by_frame = group_by_frame(tracks)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), metadata["fps"],
                             (metadata["width"], metadata["height"]))

    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {path}")

    try:
        for frame_id, frame in iter_frame(video_path):
            if frame_id < start_frame:
                continue
            if frame_id >= end_frame:
                break

            drawn = draw_tracks(frame, tracks_by_frame.get(frame_id, []))
            cv2.putText(drawn, f"frame {frame_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            writer.write(drawn)
    finally:
        writer.release()

    return path
