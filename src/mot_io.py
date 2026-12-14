from collections import defaultdict
from pathlib import Path

from src.schemas import Track, xyxy_to_xywh

# MOTChallenge text format, one box per line, frame numbers start at 1:
#   frame, id, x, y, w, h, conf, x3d, y3d, z3d                (tracker output)
#   frame, id, x, y, w, h, consider, class, visibility       (ground truth)
# Internally frame_id starts at 0 (same as src.video.iter_frame), so we add / remove 1 here.


def write_mot(tracks: list[Track], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for track in sorted(tracks, key=lambda t: (t.frame_id, t.track_id)):
        x, y, w, h = xyxy_to_xywh(track.bbox)
        lines.append(
            f"{track.frame_id + 1},{track.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},"
            f"{track.confidence:.4f},-1,-1,-1"
        )

    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def parse_mot_line(line: str, line_number: int, is_gt: bool) -> Track | None:
    values = [value.strip() for value in line.split(",")]

    if len(values) < 6:
        raise ValueError(f"Line {line_number}: expected at least 6 values, got {len(values)}")

    try:
        frame = int(float(values[0]))
        track_id = int(float(values[1]))
        x, y, w, h = (float(value) for value in values[2:6])
        score = float(values[6]) if len(values) > 6 else 1.0
    except ValueError as error:
        raise ValueError(f"Line {line_number}: cannot parse numbers: {line}") from error

    if frame < 1:
        raise ValueError(f"Line {line_number}: frame must be >= 1, got {frame}")

    # In ground truth the 7th column is a "consider" flag, 0 means ignore this box
    if is_gt:
        if score == 0:
            return None
        score = 1.0

    return Track(
        frame_id=frame - 1,
        bbox=(x, y, x + w, y + h),
        confidence=min(max(score, 0.0), 1.0),
        track_id=track_id,
    )


def read_mot(input_path: str | Path, is_gt: bool = False) -> list[Track]:
    path = Path(input_path)

    if not path.is_file():
        raise FileNotFoundError(f"MOT file not found: {path}")

    tracks = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue

        track = parse_mot_line(line, line_number, is_gt)
        if track is not None:
            tracks.append(track)

    return tracks


def group_by_frame(tracks: list[Track]) -> dict[int, list[Track]]:
    frames = defaultdict(list)

    for track in tracks:
        frames[track.frame_id].append(track)
    return dict(frames)


def group_by_id(tracks: list[Track]) -> dict[int, list[Track]]:
    identities = defaultdict(list)

    for track in sorted(tracks, key=lambda t: t.frame_id):
        identities[track.track_id].append(track)
    return dict(identities)


def filter_frames(tracks: list[Track], start_frame: int, end_frame: int) -> list[Track]:
    # Keep frames in [start_frame, end_frame), used to evaluate only the annotated segment
    if end_frame <= start_frame:
        raise ValueError(f"end_frame must be > start_frame, got {start_frame}, {end_frame}")

    return [track for track in tracks if start_frame <= track.frame_id < end_frame]
