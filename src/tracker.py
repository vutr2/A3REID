import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from src.config import load_yaml, merge_dicts, save_yaml
from src.schemas import Track
from src.utils import get_device, resolve_path


def build_tracker_yaml(tracker_config: dict, output_path: str | Path) -> Path:
    # Ultralytics reads the tracker settings from a YAML file, so we write the merged settings to the run folder
    settings = merge_dicts(load_yaml(tracker_config["config"]), tracker_config.get("overrides", {}))

    if settings.get("with_reid") and settings.get("model", "auto") != "auto":
        model_path = resolve_path(settings["model"])
        if not model_path.is_file():
            raise FileNotFoundError(f"ReID model not found: {model_path}, run scripts/download_models.py")
        settings["model"] = str(model_path)

    path = Path(output_path)
    save_yaml(settings, path)
    return path


def result_to_tracks(boxes_xyxy: np.ndarray, track_ids: np.ndarray, confidences: np.ndarray, frame_id: int,
                     frame_width: int, frame_height: int) -> list[Track]:
    tracks = []

    for box, track_id, confidence in zip(boxes_xyxy, track_ids, confidences):
        x1 = float(np.clip(box[0], 0, frame_width))
        y1 = float(np.clip(box[1], 0, frame_height))
        x2 = float(np.clip(box[2], 0, frame_width))
        y2 = float(np.clip(box[3], 0, frame_height))

        if x2 <= x1 or y2 <= y1:
            continue

        tracks.append(Track(
            frame_id=frame_id,
            bbox=(x1, y1, x2, y2),
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            track_id=int(track_id),
        ))

    return tracks


class PersonTracker:
    # One instance per video: the tracker state (Kalman filters, lost tracks, ReID features) lives in the model

    def __init__(self, config: dict, run_dir: str | Path):
        detector = config["detector"]
        model_path = resolve_path(detector["model"])

        if not model_path.is_file():
            raise FileNotFoundError(f"Detector model not found: {model_path}, run scripts/download_models.py")

        self.config = config
        self.device = get_device(config["device"])
        self.model = YOLO(str(model_path))
        self.tracker_yaml = build_tracker_yaml(config["tracker"], Path(run_dir) / "tracker.yaml")
        self.last_timing_ms: dict[str, float] = {}

    def update(self, frame: np.ndarray, frame_id: int) -> list[Track]:
        detector = self.config["detector"]

        start = time.perf_counter()
        result = self.model.track(
            frame,
            persist=True,
            tracker=str(self.tracker_yaml),
            conf=detector["confidence"],
            iou=detector["iou_threshold"],
            imgsz=detector["imgsz"],
            classes=detector["classes"],
            device=self.device,
            verbose=False,
        )[0]
        total_ms = (time.perf_counter() - start) * 1000

        # result.speed covers detection only, the tracker runs in a callback after post-processing
        detection_ms = sum(result.speed.values())
        self.last_timing_ms = {
            "preprocess": result.speed["preprocess"],
            "inference": result.speed["inference"],
            "postprocess": result.speed["postprocess"],
            "tracking": max(total_ms - detection_ms, 0.0),
            "pipeline": total_ms,
        }

        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []

        height, width = frame.shape[:2]
        return result_to_tracks(
            boxes.xyxy.cpu().numpy(),
            boxes.id.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            frame_id,
            width,
            height,
        )
