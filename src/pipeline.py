import time
from pathlib import Path

from src.config import load_yaml, save_yaml
from src.evaluation import summarize_tracks
from src.mot_io import write_mot
from src.profiler import Profiler
from src.schemas import Track
from src.tracker import PersonTracker
from src.utils import compute_sha256, get_system_info, now_iso, resolve_path, save_json, set_seed
from src.video import get_video_metadata, iter_frame, validate_data


def run_pipeline(video_path: str | Path, config: dict, output_dir: str | Path, max_frames: int | None = None,
                 warmup_frames: int = 10) -> dict:
    path = Path(video_path)
    output_path = Path(output_dir)

    # Validate inputs
    if not validate_data(path):
        raise ValueError(f"Invalid video: {path}")

    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be > 0, got {max_frames}")

    output_path.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    save_yaml(config, output_path / "config.yaml")

    metadata = get_video_metadata(path)
    tracker = PersonTracker(config, output_path)
    profiler = Profiler()

    tracks: list[Track] = []
    num_frames = 0

    profiler.start()
    frames = iter_frame(path)
    while True:
        # Decoding is timed separately: it depends on the video codec, not on the model
        decode_start = time.perf_counter()
        item = next(frames, None)
        decode_ms = (time.perf_counter() - decode_start) * 1000

        if item is None:
            break
        frame_id, frame = item

        frame_tracks = tracker.update(frame, frame_id)
        tracks.extend(frame_tracks)

        timing = dict(tracker.last_timing_ms)
        timing["decode"] = decode_ms
        timing["total"] = decode_ms + timing["pipeline"]
        profiler.add_frame(timing)

        num_frames += 1
        if max_frames is not None and num_frames >= max_frames:
            break
    frames.close()
    profiler.stop()

    write_mot(tracks, output_path / "tracks.txt")

    detector_model = resolve_path(config["detector"]["model"])
    tracker_settings = load_yaml(tracker.tracker_yaml)
    reid_model = None

    if tracker_settings.get("with_reid"):
        reid_model = Path(tracker_settings.get("model", "auto")).name

    report = {
        "created_at": now_iso(),
        "config_name": config["name"],
        "video": metadata["filename"],
        "video_sha256": compute_sha256(path),
        "detector_sha256": compute_sha256(detector_model),
        "tracker_yaml": str(tracker.tracker_yaml.name),
        "reid_model": reid_model,
        "device": tracker.device,
        "frames_processed": num_frames,
        "video_metadata": metadata,
        "track_stats": summarize_tracks(
            tracks,
            fps=metadata["fps"],
            num_frames=num_frames,
            frame_width=metadata["width"],
            frame_height=metadata["height"],
        ),
        "performance": profiler.summary(warmup_frames=min(warmup_frames, num_frames - 1)),
        "system": get_system_info(),
    }

    save_json(report, output_path / "run.json")
    return report
