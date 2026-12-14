import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_gt_path, get_video_path, load_dataset
from src.utils import compute_sha256, load_json

# Checks that every input of the experiment is byte-identical to the one the results were made with:
# videos (configs/dataset.yaml), ground truth (manifest.json next to gt.txt) and model weights (models/manifest.json).


def main():
    parser = argparse.ArgumentParser(description="Verify sha256 of videos, ground truth and model weights")
    parser.add_argument("--require-gt", action="store_true", help="fail if a video has no ground truth")
    args = parser.parse_args()

    dataset = load_dataset()
    problems = []

    for name, video in dataset["videos"].items():
        path = get_video_path(dataset, name)
        if not path.is_file():
            problems.append(f"missing video {path}")
            continue
        ok = compute_sha256(path) == video["sha256"]
        print(f"video {name:7s} {'OK' if ok else 'SHA256 MISMATCH'}")
        if not ok:
            problems.append(f"video {name} sha256 differs from configs/dataset.yaml")

        gt_path = get_gt_path(dataset, name)
        manifest_path = gt_path.parent / "manifest.json"
        if gt_path.is_file() and manifest_path.is_file():
            manifest = load_json(manifest_path)
            gt_ok = compute_sha256(gt_path) == manifest["gt_sha256"]
            video_ok = manifest["video_sha256"] == video["sha256"]
            print(f"gt    {name:7s} {'OK' if gt_ok and video_ok else 'MISMATCH'} "
                  f"(frames {manifest['start_frame']}-{manifest['end_frame']}, {manifest['num_boxes']} boxes)")
            if not (gt_ok and video_ok):
                problems.append(f"ground truth {name} does not match its manifest / video")
        elif args.require_gt:
            problems.append(f"no ground truth for {name} ({gt_path})")
        else:
            print(f"gt    {name:7s} not present")

    models = load_json(PROJECT_ROOT / "models" / "manifest.json")["files"]
    for key, entry in models.items():
        path = PROJECT_ROOT / "models" / key
        if not path.is_file():
            problems.append(f"missing model {key} (run scripts/download_models.py)")
            continue
        ok = compute_sha256(path) == entry["sha256"]
        print(f"model {key:28s} {'OK' if ok else 'SHA256 MISMATCH'}")
        if not ok:
            problems.append(f"model {key} sha256 differs from models/manifest.json")

    if problems:
        print("\n".join(["", "PROBLEMS:"] + problems))
        sys.exit(1)
    print("All inputs verified.")


if __name__ == "__main__":
    main()
