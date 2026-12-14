import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_gt_path, get_video_path, load_dataset
from src.evaluation import load_ground_truth
from src.mot_io import group_by_frame, read_mot
from src.utils import load_json
from src.video import extract_frame
from src.visualization import blur_heads, save_event_image

# Builds an anonymised ID-switch figure for the report: the same before / after view as results/*/failures/,
# but redrawn from the video with the head of every person (tracker boxes and ground-truth boxes) blurred.


def main():
    parser = argparse.ArgumentParser(description="Anonymised before / after image of one ID switch")
    parser.add_argument("--run", type=Path, required=True, help="e.g. results/improved/square")
    parser.add_argument("--after-frame", type=int, required=True)
    parser.add_argument("--old-id", type=int, required=True)
    parser.add_argument("--new-id", type=int, required=True)
    parser.add_argument("--crop-scale", type=float, default=2.0, help="context around the person (box size x scale)")
    parser.add_argument("--output", type=Path, required=True, help="PNG file, e.g. docs/assets/id_switch/x.png")
    args = parser.parse_args()

    run_dir = (PROJECT_ROOT / args.run).resolve()
    run = load_json(run_dir / "run.json")
    video_name = Path(run["video"]).stem
    dataset = load_dataset()

    events = [e for e in load_json(run_dir / "failures.json")["events"]
              if e["after_frame"] == args.after_frame and e["old_id"] == args.old_id and e["new_id"] == args.new_id]
    if not events:
        raise ValueError("No such ID switch in failures.json (check frame and IDs)")
    event = events[0]

    tracks_by_frame = group_by_frame(read_mot(run_dir / "tracks.txt"))
    ground_truth = load_ground_truth(get_gt_path(dataset, video_name))
    gt_by_frame = group_by_frame(ground_truth[0]) if ground_truth else {}

    frame_ids = [event["before_frame"], event["after_frame"]]
    frames = extract_frame(get_video_path(dataset, video_name), frame_ids)

    # Blur everybody the tracker found and everybody in the ground truth (people the tracker missed too)
    anonymised = {}
    for frame_id in frame_ids:
        boxes = [t.bbox for t in tracks_by_frame.get(frame_id, [])] + [t.bbox for t in gt_by_frame.get(frame_id, [])]
        anonymised[frame_id] = blur_heads(frames[frame_id], boxes)

    if args.output.suffix.lower() != ".png":
        raise ValueError("Use a .png output (*.jpg is git-ignored on purpose for raw crops)")
    save_event_image(anonymised, tracks_by_frame, event, args.output, crop_scale=args.crop_scale)
    print(f"Saved: {args.output}  ({video_name}, frames {frame_ids}, ID {args.old_id} -> {args.new_id})")


if __name__ == "__main__":
    main()
