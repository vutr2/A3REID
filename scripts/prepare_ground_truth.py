import argparse
import io
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_gt_path, get_video_path, load_dataset
from src.utils import compute_sha256, load_json, now_iso, save_json
from src.video import get_video_metadata


def read_export(export_path: Path) -> str:
    # Accept the CVAT "MOT 1.1" export zip or a plain gt.txt
    if export_path.suffix == ".zip":
        with zipfile.ZipFile(export_path) as archive:
            names = [name for name in archive.namelist() if name.endswith("gt/gt.txt") or name == "gt.txt"]
            if not names:
                raise ValueError(f"No gt/gt.txt inside {export_path}")
            return io.TextIOWrapper(archive.open(names[0]), encoding="utf-8").read()

    return export_path.read_text(encoding="utf-8")


def shift_frames(text: str, start_frame: int, num_frames: int) -> list[str]:
    # CVAT frame 1 = first image of the segment = video frame start_frame (0-based) = MOT frame start_frame + 1
    lines = []

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue

        values = [value.strip() for value in line.split(",")]
        if len(values) < 6:
            raise ValueError(f"Line {line_number}: expected at least 6 values: {line}")

        local_frame = int(float(values[0]))
        if not 1 <= local_frame <= num_frames:
            raise ValueError(f"Line {line_number}: frame {local_frame} outside the segment (1..{num_frames})")

        consider = values[6] if len(values) > 6 else "1"
        visibility = values[8] if len(values) > 8 else "1"
        values = [str(local_frame + start_frame), values[1], *values[2:6], consider, "1", visibility]
        lines.append(",".join(values))

    return lines


def main():
    parser = argparse.ArgumentParser(description="Turn a corrected CVAT export into ground truth")
    parser.add_argument("--video", required=True)
    parser.add_argument("--export", type=Path, required=True, help="CVAT 'MOT 1.1' export zip or gt.txt")
    parser.add_argument("--annotator", required=True, help="who corrected the annotations")
    args = parser.parse_args()

    dataset = load_dataset()
    segment = load_json(PROJECT_ROOT / "data" / "preannotations" / args.video / "segment.json")
    video_path = get_video_path(dataset, args.video)

    if segment["video_sha256"] != compute_sha256(video_path):
        raise ValueError("The video changed since the pre-annotations were created (sha256 mismatch)")

    lines = shift_frames(read_export(args.export), segment["start_frame"], segment["num_images"])

    gt_path = get_gt_path(dataset, args.video)
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    save_json({
        "video": args.video,
        "video_sha256": segment["video_sha256"],
        "start_frame": segment["start_frame"],
        "end_frame": segment["end_frame"],
        "fps": get_video_metadata(video_path)["fps"],
        "source": f"CVAT MOT 1.1 export ({args.export.name}), pre-annotated by config '{segment['config']}' "
                  f"and corrected by hand",
        "annotator": args.annotator,
        "rules": "docs/report.md (Appendix A - Ground truth and evaluation criteria)",
        "gt_sha256": compute_sha256(gt_path),
        "num_boxes": len(lines),
        "created_at": now_iso(),
    }, gt_path.parent / "manifest.json")

    print(f"Saved ground truth to: {gt_path} ({len(lines)} boxes)")
    print(f"Next: python scripts/validate_annotations.py --videos {args.video}")


if __name__ == "__main__":
    main()
