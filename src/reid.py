from pathlib import Path

import numpy as np

from src.evaluation import compute_reid_metrics
from src.mot_io import group_by_id
from src.schemas import Track, xyxy_to_xywh
from src.utils import resolve_path
from src.video import extract_frame


class ReIDEncoder:
    # Thin wrapper around the Ultralytics ReID encoder used inside BoT-SORT, so evaluation uses the same embeddings

    def __init__(self, model_path: str | Path, device: str | None = None):
        from ultralytics.trackers.utils.reid import ReID

        path = resolve_path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ReID model not found: {path}")

        self.model_path = path
        self.encoder = ReID(str(path), device=device)

    def encode(self, frame: np.ndarray, bboxes: list) -> np.ndarray:
        if not bboxes:
            return np.zeros((0, 0), dtype=np.float32)

        # The Ultralytics encoder expects boxes as (center x, center y, w, h)
        boxes = []
        for bbox in bboxes:
            x, y, w, h = xyxy_to_xywh(tuple(float(v) for v in bbox))
            boxes.append([x + w / 2, y + h / 2, w, h])

        features = self.encoder(frame, np.asarray(boxes, dtype=np.float32))
        dimension = next((len(f) for f in features if f is not None), 0)
        return np.stack([f if f is not None else np.zeros(dimension, dtype=np.float32) for f in features])


def build_reid_samples(gt: list[Track], step: int, segment_frames: int, min_height_px: float = 40.0) -> list[dict]:
    # Take one crop every `step` frames for every GT identity. Crops in the same time segment of the same
    # person form a group: they are not used as correct matches for each other (too easy, nearly identical).
    samples = []

    for track_id, boxes in group_by_id(gt).items():
        for track in boxes[::step]:
            if track.bbox[3] - track.bbox[1] < min_height_px:
                continue
            samples.append({
                "frame_id": track.frame_id,
                "identity": track_id,
                "group": track.frame_id // segment_frames,
                "bbox": track.bbox,
            })

    return samples


def evaluate_reid_model(model_path: str | Path, video_path: str | Path, gt: list[Track], fps: float,
                        step_sec: float = 0.5, segment_sec: float = 2.0, device: str | None = None) -> dict:
    step = max(1, int(round(step_sec * fps)))
    samples = build_reid_samples(gt, step, max(1, int(round(segment_sec * fps))))

    if len(samples) < 2:
        raise ValueError("Not enough ground-truth crops to evaluate ReID")

    encoder = ReIDEncoder(model_path, device=device)
    frames = extract_frame(video_path, sorted({s["frame_id"] for s in samples}))

    features = []
    for frame_id in sorted(frames):
        frame_samples = [s for s in samples if s["frame_id"] == frame_id]
        embeddings = encoder.encode(frames[frame_id], [s["bbox"] for s in frame_samples])
        for sample, embedding in zip(frame_samples, embeddings):
            sample["feature"] = embedding
            features.append(sample)

    feats = np.stack([s["feature"] for s in features])
    ids = np.asarray([s["identity"] for s in features])
    groups = np.asarray([s["group"] for s in features])

    # Every crop is a query against all the other crops (all-vs-all, same-group matches removed)
    result = compute_reid_metrics(feats, ids, feats, ids, query_groups=groups, gallery_groups=groups)
    result.update({
        "model": Path(model_path).name,
        "num_crops": len(features),
        "num_identities": len(set(ids.tolist())),
        "step_sec": step_sec,
        "segment_sec": segment_sec,
    })
    return result
