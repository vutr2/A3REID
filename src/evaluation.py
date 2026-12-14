import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.association import assign_valid_pairs, iou_matrix, match_boxes
from src.mot_io import filter_frames, group_by_frame, group_by_id, read_mot
from src.schemas import Track
from src.utils import relative_to_project


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def _frame_range(gt: list[Track], pred: list[Track], frame_ids: Iterable[int] | None) -> list[int]:
    if frame_ids is not None:
        return sorted(set(frame_ids))
    return sorted({t.frame_id for t in gt} | {t.frame_id for t in pred})


def evaluate_detection(gt: list[Track], pred: list[Track], iou_threshold: float = 0.5,
                       frame_ids: Iterable[int] | None = None) -> dict:
    # Per frame one-to-one matching, a prediction is a TP if IoU >= threshold with an unmatched GT box
    gt_frames = group_by_frame(gt)
    pred_frames = group_by_frame(pred)

    tp = fp = fn = 0
    for frame_id in _frame_range(gt, pred, frame_ids):
        gt_boxes = [t.bbox for t in gt_frames.get(frame_id, [])]
        pred_boxes = [t.bbox for t in pred_frames.get(frame_id, [])]

        matches = match_boxes(gt_boxes, pred_boxes, iou_threshold)
        tp += len(matches)
        fp += len(pred_boxes) - len(matches)
        fn += len(gt_boxes) - len(matches)

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)

    return {
        "iou_threshold": iou_threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(_safe_divide(2 * precision * recall, precision + recall), 4),
    }


def match_frame_clear_mot(gt_tracks: list[Track], pred_tracks: list[Track], last_match: dict[int, int],
                          iou_threshold: float) -> list[tuple[int, int, float]]:
    # CLEAR MOT rule: keep last frame's GT -> prediction pairs if they still overlap,
    # then match the remaining boxes with the Hungarian algorithm
    if not gt_tracks or not pred_tracks:
        return []

    ious = iou_matrix([t.bbox for t in gt_tracks], [t.bbox for t in pred_tracks])
    pred_index = {t.track_id: j for j, t in enumerate(pred_tracks)}

    matches = []
    used_gt, used_pred = set(), set()

    for i, gt_track in enumerate(gt_tracks):
        previous = last_match.get(gt_track.track_id)
        j = pred_index.get(previous)

        if j is not None and j not in used_pred and ious[i, j] >= iou_threshold:
            matches.append((i, j, float(ious[i, j])))
            used_gt.add(i)
            used_pred.add(j)

    free_gt = [i for i in range(len(gt_tracks)) if i not in used_gt]
    free_pred = [j for j in range(len(pred_tracks)) if j not in used_pred]

    if free_gt and free_pred:
        sub = ious[np.ix_(free_gt, free_pred)]

        for r, c in assign_valid_pairs(sub, iou_threshold):
            matches.append((free_gt[r], free_pred[c], float(sub[r, c])))

    return matches


def compute_idf1(gt: list[Track], pred: list[Track], iou_threshold: float = 0.5) -> dict:
    # IDF1 (Ristani et al. 2016): one global GT id <-> predicted id assignment that maximises
    # the number of frames where the paired boxes overlap with IoU >= threshold
    gt_ids = sorted({t.track_id for t in gt})
    pred_ids = sorted({t.track_id for t in pred})

    if not gt_ids or not pred_ids:
        return {"idf1": 0.0, "idp": 0.0, "idr": 0.0, "idtp": 0, "idfp": len(pred), "idfn": len(gt)}

    gt_index = {track_id: i for i, track_id in enumerate(gt_ids)}
    pred_index = {track_id: j for j, track_id in enumerate(pred_ids)}
    overlap = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)

    gt_frames = group_by_frame(gt)
    pred_frames = group_by_frame(pred)

    for frame_id, gt_tracks in gt_frames.items():
        pred_tracks = pred_frames.get(frame_id, [])
        if not pred_tracks:
            continue

        ious = iou_matrix([t.bbox for t in gt_tracks], [t.bbox for t in pred_tracks])
        for i, j in zip(*np.nonzero(ious >= iou_threshold)):
            overlap[gt_index[gt_tracks[i].track_id], pred_index[pred_tracks[j].track_id]] += 1

    rows, cols = linear_sum_assignment(-overlap)
    idtp = int(overlap[rows, cols].sum())
    idfn = len(gt) - idtp
    idfp = len(pred) - idtp

    return {
        "idf1": round(_safe_divide(2 * idtp, 2 * idtp + idfp + idfn), 4),
        "idp": round(_safe_divide(idtp, idtp + idfp), 4),
        "idr": round(_safe_divide(idtp, idtp + idfn), 4),
        "idtp": idtp,
        "idfp": idfp,
        "idfn": idfn,
    }


def evaluate_tracking(gt: list[Track], pred: list[Track], fps: float, iou_threshold: float = 0.5,
                      frame_ids: Iterable[int] | None = None) -> dict:
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")

    frames = _frame_range(gt, pred, frame_ids)
    frame_set = set(frames)
    gt = [t for t in gt if t.frame_id in frame_set]
    pred = [t for t in pred if t.frame_id in frame_set]

    gt_frames = group_by_frame(gt)
    pred_frames = group_by_frame(pred)

    last_match: dict[int, int] = {}
    tracked_frames = defaultdict(int)
    was_tracked: dict[int, bool] = {}
    fragmentations = 0
    id_switch_events = []
    tp = fp = fn = 0
    iou_sum = 0.0

    for frame_id in frames:
        gt_tracks = gt_frames.get(frame_id, [])
        pred_tracks = pred_frames.get(frame_id, [])
        matches = match_frame_clear_mot(gt_tracks, pred_tracks, last_match, iou_threshold)
        matched_gt = {i for i, _, _ in matches}

        for i, j, overlap in matches:
            gt_id = gt_tracks[i].track_id
            pred_id = pred_tracks[j].track_id

            if gt_id in last_match and last_match[gt_id] != pred_id:
                id_switch_events.append({
                    "frame_id": frame_id,
                    "gt_id": gt_id,
                    "previous_pred_id": last_match[gt_id],
                    "new_pred_id": pred_id,
                    "bbox": list(gt_tracks[i].bbox),
                })

            last_match[gt_id] = pred_id
            tracked_frames[gt_id] += 1
            iou_sum += overlap

        # A fragmentation is a GT trajectory that was tracked, lost, then tracked again
        for i, gt_track in enumerate(gt_tracks):
            is_tracked = i in matched_gt
            if is_tracked and was_tracked.get(gt_track.track_id) is False:
                fragmentations += 1
            if gt_track.track_id in was_tracked or is_tracked:
                was_tracked[gt_track.track_id] = is_tracked

        tp += len(matches)
        fp += len(pred_tracks) - len(matches)
        fn += len(gt_tracks) - len(matches)

    num_gt = len(gt)
    id_switches = len(id_switch_events)
    duration_min = len(frames) / fps / 60
    gt_lengths = {track_id: len(boxes) for track_id, boxes in group_by_id(gt).items()}
    ratios = [tracked_frames[track_id] / length for track_id, length in gt_lengths.items()]

    result = {
        "iou_threshold": iou_threshold,
        "num_frames": len(frames),
        "duration_min": round(duration_min, 3),
        "num_gt_boxes": num_gt,
        "num_pred_boxes": len(pred),
        "num_gt_ids": len(gt_lengths),
        "num_pred_ids": len({t.track_id for t in pred}),
        "mota": round(1 - _safe_divide(fn + fp + id_switches, num_gt), 4) if num_gt else 0.0,
        "motp_iou": round(_safe_divide(iou_sum, tp), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(_safe_divide(tp, tp + fp), 4),
        "recall": round(_safe_divide(tp, tp + fn), 4),
        "id_switches": id_switches,
        "id_switches_per_min": round(_safe_divide(id_switches, duration_min), 3),
        "fragmentations": fragmentations,
        "mostly_tracked": sum(ratio >= 0.8 for ratio in ratios),
        "mostly_lost": sum(ratio <= 0.2 for ratio in ratios),
        "id_switch_events": id_switch_events,
    }
    result.update(compute_idf1(gt, pred, iou_threshold))
    return result


def _touches_border(track: Track, frame_width: int, frame_height: int, margin: int) -> bool:
    x1, y1, x2, y2 = track.bbox
    return x1 <= margin or y1 <= margin or x2 >= frame_width - margin or y2 >= frame_height - margin


def summarize_tracks(tracks: list[Track], fps: float, num_frames: int, frame_width: int, frame_height: int,
                     border_margin: int = 20, short_track_sec: float = 1.0) -> dict:
    # Ground-truth-free statistics. They do not prove an ID switch, they only point to likely ones:
    # a track that starts (or ends) in the middle of the image, not at the image border, usually means
    # the person was already there and the tracker gave them a new ID (fragmentation / ID switch).
    if fps <= 0 or num_frames <= 0:
        raise ValueError(f"fps and num_frames must be > 0, got {fps}, {num_frames}")

    identities = group_by_id(tracks)
    lengths_sec = []
    interior_births = interior_deaths = 0
    warmup_frames = int(fps)

    for boxes in identities.values():
        first, last = boxes[0], boxes[-1]
        lengths_sec.append((last.frame_id - first.frame_id + 1) / fps)

        if first.frame_id >= warmup_frames and not _touches_border(first, frame_width, frame_height, border_margin):
            interior_births += 1
        if last.frame_id < num_frames - warmup_frames and not _touches_border(last, frame_width, frame_height, border_margin):
            interior_deaths += 1

    duration_min = num_frames / fps / 60
    lengths = np.asarray(lengths_sec) if lengths_sec else np.zeros(1)

    return {
        "num_frames": num_frames,
        "duration_min": round(duration_min, 3),
        "num_boxes": len(tracks),
        "boxes_per_frame": round(len(tracks) / num_frames, 3),
        "num_ids": len(identities),
        "ids_per_min": round(len(identities) / duration_min, 2),
        "track_length_sec_mean": round(float(lengths.mean()), 2),
        "track_length_sec_median": round(float(np.median(lengths)), 2),
        "short_tracks": int(sum(length < short_track_sec for length in lengths_sec)),
        "interior_births": interior_births,
        "interior_births_per_min": round(interior_births / duration_min, 2),
        "interior_deaths": interior_deaths,
    }


def compute_reid_metrics(query_features: np.ndarray, query_ids: np.ndarray, gallery_features: np.ndarray,
                         gallery_ids: np.ndarray, query_groups: np.ndarray | None = None,
                         gallery_groups: np.ndarray | None = None) -> dict:
    # Rank-k and mAP with cosine similarity (Market-1501 protocol). Gallery items in the same group
    # (same camera / same time segment) as the query are skipped, so a person is not matched
    # with a nearly identical crop from the next frame.
    query_features = np.asarray(query_features, dtype=np.float64)
    gallery_features = np.asarray(gallery_features, dtype=np.float64)

    if len(query_features) == 0 or len(gallery_features) == 0:
        raise ValueError("Query and gallery must not be empty")

    query_features /= np.linalg.norm(query_features, axis=1, keepdims=True) + 1e-12
    gallery_features /= np.linalg.norm(gallery_features, axis=1, keepdims=True) + 1e-12
    similarity = query_features @ gallery_features.T

    rank1 = rank5 = 0
    average_precisions = []

    for q in range(len(query_features)):
        keep = np.ones(len(gallery_features), dtype=bool)
        if query_groups is not None and gallery_groups is not None:
            keep = ~((gallery_ids == query_ids[q]) & (gallery_groups == query_groups[q]))

        order = np.argsort(-similarity[q][keep])
        matches = (gallery_ids[keep][order] == query_ids[q])

        if not matches.any():
            continue

        rank1 += int(matches[:1].any())
        rank5 += int(matches[:5].any())
        hits = np.cumsum(matches)
        precision_at_hit = hits[matches] / (np.flatnonzero(matches) + 1)
        average_precisions.append(precision_at_hit.mean())

    valid = len(average_precisions)
    return {
        "num_queries": valid,
        "num_gallery": len(gallery_features),
        "rank1": round(_safe_divide(rank1, valid), 4),
        "rank5": round(_safe_divide(rank5, valid), 4),
        "mAP": round(float(np.mean(average_precisions)) if valid else 0.0, 4),
    }


def load_ground_truth(gt_path: str | Path) -> tuple[list[Track], list[int]] | None:
    # Ground truth lives next to a manifest.json that says which frames were annotated
    path = Path(gt_path)
    manifest_path = path.parent / "manifest.json"

    if not path.is_file() or not manifest_path.is_file():
        return None

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    start_frame, end_frame = manifest["start_frame"], manifest["end_frame"]
    gt = filter_frames(read_mot(path, is_gt=True), start_frame, end_frame)
    return gt, list(range(start_frame, end_frame))


def evaluate_run(run_dir: str | Path, gt_path: str | Path, iou_threshold: float = 0.5) -> dict | None:
    run_path = Path(run_dir)
    ground_truth = load_ground_truth(gt_path)

    if ground_truth is None:
        return None

    gt, frame_ids = ground_truth
    with (run_path / "run.json").open("r", encoding="utf-8") as file:
        run = json.load(file)

    pred = read_mot(run_path / "tracks.txt")
    fps = run["video_metadata"]["fps"]

    tracking = evaluate_tracking(gt, pred, fps=fps, iou_threshold=iou_threshold, frame_ids=frame_ids)
    detection = evaluate_detection(gt, pred, iou_threshold=iou_threshold, frame_ids=frame_ids)

    return {
        "gt_path": relative_to_project(gt_path),
        "annotated_frames": [frame_ids[0], frame_ids[-1] + 1],
        "detection": detection,
        "tracking": tracking,
    }
