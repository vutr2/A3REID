import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_video_path, load_config, load_dataset
from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Run detection + tracking on the dataset videos")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--videos", nargs="+", default=None, help="video names from configs/dataset.yaml (default: all)")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: results/<config name>")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = load_dataset()
    videos = args.videos or list(dataset["videos"])
    output_dir = args.output_dir or PROJECT_ROOT / "results" / config["name"]

    for video_name in videos:
        print(f"[{config['name']}] {video_name}")

        report = run_pipeline(
            get_video_path(dataset, video_name),
            config,
            output_dir / video_name,
            max_frames=args.max_frames,
        )

        stats = report["track_stats"]
        performance = report["performance"]
        print(f"  ids={stats['num_ids']}  interior_births/min={stats['interior_births_per_min']}  "
              f"fps={performance['fps_end_to_end']}  rss_peak={performance['rss_mb_peak']} MB")

    print(f"Saved results to: {output_dir}")


if __name__ == "__main__":
    main()
