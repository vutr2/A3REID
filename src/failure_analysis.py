from collections import Counter
from pathlib import Path

import numpy as np

from src.mot_io import group_by_frame, group_by_id
from src.schemas import BBox, Track
from src.video import extract_frame
from src.visualization import save_event_image

CAUSES = ["occlusion", "small_target", "weak_detection", "long_gap", "appearance_or_motion_change"]


def box_center(bbox: BBox) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2


def box_height(bbox: BBox) -> float:
    return bbox[3] - bbox[1]


def intersection_over_area(box: BBox, other: BBox) -> float:
    # Fraction of `box` covered by `other` (IoA), better than IoU to detect a person hidden behind another
    x1, y1 = max(box[0], other[0]), max(box[1], other[1])
    x2, y2 = min(box[2], other[2]), min(box[3], other[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    return intersection / area if area > 0 else 0.0


def find_probable_id_switches(tracks: list[Track], fps: float, max_gap_sec: float = 5.0,
                              max_distance_ratio: float = 1.0, max_height_ratio: float = 1.5,
                              warmup_frames: int | None = None) -> list[dict]:
    # Without ground truth: a new ID that appears close to where another ID disappeared shortly before
    # is very likely the same person who got a new ID (the tracker failed to re-identify them).
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")

    identities = group_by_id(tracks)
    max_gap = int(round(max_gap_sec * fps))
    warmup_frames = int(fps) if warmup_frames is None else warmup_frames

    deaths = [(boxes[-1], track_id) for track_id, boxes in identities.items()]
    births = sorted(((boxes[0], track_id) for track_id, boxes in identities.items()), key=lambda b: b[0].frame_id)

    used_old_ids = set()
    events = []

    for first, new_id in births:
        if first.frame_id < warmup_frames:
            continue

        best = None
        for last, old_id in deaths:
            gap = first.frame_id - last.frame_id
            if old_id == new_id or old_id in used_old_ids or not 1 <= gap <= max_gap:
                continue

            # The two boxes must have a similar size, otherwise they are not the same person
            heights = sorted([box_height(last.bbox), box_height(first.bbox)])
            if heights[1] > max_height_ratio * heights[0]:
                continue

            (cx1, cy1), (cx2, cy2) = box_center(last.bbox), box_center(first.bbox)
            distance = float(np.hypot(cx1 - cx2, cy1 - cy2))
            limit = max_distance_ratio * max(box_height(last.bbox), box_height(first.bbox))

            if distance <= limit and (best is None or distance < best[0]):
                best = (distance, last, old_id, gap)

        if best is None:
            continue

        distance, last, old_id, gap = best
        used_old_ids.add(old_id)
        events.append({
            "source": "proxy",
            "old_id": old_id,
            "new_id": new_id,
            "before_frame": last.frame_id,
            "after_frame": first.frame_id,
            "gap_frames": gap,
            "distance_px": round(distance, 1),
            "before_bbox": list(last.bbox),
            "after_bbox": list(first.bbox),
            "before_confidence": round(last.confidence, 3),
        })

    return events


def gt_switches_to_events(id_switch_events: list[dict], pred: list[Track]) -> list[dict]:
    # Convert evaluate_tracking() ID switches to the same event format (needs the last box of the old ID)
    pred_by_id = group_by_id(pred)
    events = []

    for switch in id_switch_events:
        old_boxes = [t for t in pred_by_id.get(switch["previous_pred_id"], []) if t.frame_id < switch["frame_id"]]
        if not old_boxes:
            continue

        last = old_boxes[-1]
        events.append({
            "source": "ground_truth",
            "gt_id": switch["gt_id"],
            "old_id": switch["previous_pred_id"],
            "new_id": switch["new_pred_id"],
            "before_frame": last.frame_id,
            "after_frame": switch["frame_id"],
            "gap_frames": switch["frame_id"] - last.frame_id,
            "before_bbox": list(last.bbox),
            "after_bbox": switch["bbox"],
            "before_confidence": round(last.confidence, 3),
        })

    return events


def classify_event(event: dict, tracks_by_frame: dict[int, list[Track]], track_buffer: int,
                   small_height_px: float = 60.0, weak_confidence: float = 0.4) -> dict:
    # Simple rules, checked in order; all flags are kept so one event can have several causes
    before = tuple(event["before_bbox"])
    others = [t for t in tracks_by_frame.get(event["before_frame"], []) if t.track_id != event["old_id"]]
    max_covered = max((intersection_over_area(before, t.bbox) for t in others), default=0.0)

    flags = {
        "occlusion": max_covered >= 0.3,
        "small_target": box_height(before) < small_height_px,
        "weak_detection": event["before_confidence"] < weak_confidence,
        "long_gap": event["gap_frames"] > track_buffer,
    }

    cause = next((name for name in CAUSES[:-1] if flags[name]), "appearance_or_motion_change")
    return {**event, "cause": cause, "flags": flags, "max_covered_by_other": round(max_covered, 2)}


def analyze_failures(tracks: list[Track], video_path: str | Path, fps: float, track_buffer: int,
                     output_dir: str | Path, duration_min: float, gt_events: list[dict] | None = None,
                     max_images: int = 12) -> dict:
    # duration_min is the length of the frames the events were counted on: the annotated segment for
    # ground-truth ID switches, the processed frames for proxy events. It is required on purpose: the old
    # default (last tracked frame of the whole video) gave a wrong rate for GT events, which only exist
    # inside the annotated segment.
    if duration_min <= 0:
        raise ValueError(f"duration_min must be > 0, got {duration_min}")

    tracks_by_frame = group_by_frame(tracks)
    events = gt_events if gt_events is not None else find_probable_id_switches(tracks, fps)
    events = [classify_event(event, tracks_by_frame, track_buffer) for event in events]

    # Save images for a spread of events over the whole video (not only the first ones)
    selected = events
    if len(events) > max_images:
        indices = np.linspace(0, len(events) - 1, max_images).round().astype(int)
        selected = [events[i] for i in sorted(set(indices))]

    frame_ids = sorted({e["before_frame"] for e in selected} | {e["after_frame"] for e in selected})
    frames = extract_frame(video_path, frame_ids) if frame_ids else {}

    output_path = Path(output_dir)
    images = []
    for index, event in enumerate(selected):
        name = f"{index:02d}_{event['cause']}_f{event['after_frame']}_id{event['old_id']}to{event['new_id']}.jpg"
        images.append(str(save_event_image(frames, tracks_by_frame, event, output_path / name).name))

    return {
        "source": "ground_truth" if gt_events is not None else "proxy",
        "num_events": len(events),
        "duration_min": round(duration_min, 4),
        "events_per_min": round(len(events) / duration_min, 2),
        "cause_counts": {cause: Counter(e["cause"] for e in events).get(cause, 0) for cause in CAUSES},
        "flag_counts": {flag: sum(e["flags"][flag] for e in events) for flag in CAUSES[:-1]},
        "images": images,
        "events": events,
    }
