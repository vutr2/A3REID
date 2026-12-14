import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_gt_path, get_video_path, load_dataset, load_experiments
from src.evaluation import evaluate_run
from src.pipeline import run_pipeline
from src.utils import load_json, save_json


def build_row(config: dict, video_name: str, run: dict, evaluation: dict | None) -> dict:
    stats = run["track_stats"]
    performance = run["performance"]

    row = {
        "experiment": config["name"],
        "description": config.get("description", ""),
        "video": video_name,
        "frames": run["frames_processed"],
        "num_ids": stats["num_ids"],
        "ids_per_min": stats["ids_per_min"],
        "boxes_per_frame": stats["boxes_per_frame"],
        "track_length_sec_median": stats["track_length_sec_median"],
        "short_tracks": stats["short_tracks"],
        "interior_births_per_min": stats["interior_births_per_min"],
        "fps_end_to_end": performance["fps_end_to_end"],
        "latency_p95_ms": performance["stages"]["total"]["p95_ms"],
        "gpu_util_percent_mean": performance["gpu_util_percent_mean"],
        "rss_mb_peak": performance["rss_mb_peak"],
    }

    # Ground-truth metrics are only filled when the video has been annotated
    if evaluation is not None:
        tracking = evaluation["tracking"]
        row.update({
            "idf1": tracking["idf1"],
            "mota": tracking["mota"],
            "id_switches": tracking["id_switches"],
            "id_switches_per_min": tracking["id_switches_per_min"],
            "precision": evaluation["detection"]["precision"],
            "recall": evaluation["detection"]["recall"],
            "gt_ids": tracking["num_gt_ids"],
            "pred_ids_in_gt_range": tracking["num_pred_ids"],
        })
    return row


def save_csv(rows: list[dict], output_path: Path) -> None:
    columns = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run the ablation defined in configs/experiments.yaml")
    parser.add_argument("--experiments", default="configs/experiments.yaml")
    parser.add_argument("--videos", nargs="+", default=None)
    parser.add_argument("--only", nargs="+", default=None, help="run only these experiment names")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "experiments")
    parser.add_argument("--force", action="store_true", help="re-run experiments that already have results")
    args = parser.parse_args()

    dataset = load_dataset()
    configs = load_experiments(args.experiments)
    videos = args.videos or list(dataset["videos"])

    if args.only:
        configs = [config for config in configs if config["name"] in args.only]

    rows = []
    for config in configs:
        for video_name in videos:
            run_dir = args.output_dir / config["name"] / video_name

            if args.force or not (run_dir / "run.json").is_file():
                print(f"Running {config['name']} on {video_name}")
                run_pipeline(get_video_path(dataset, video_name), config, run_dir)
            else:
                print(f"Skipping {config['name']} on {video_name} (already done, use --force)")

            run = load_json(run_dir / "run.json")
            evaluation = evaluate_run(run_dir, get_gt_path(dataset, video_name))
            if evaluation is not None:
                save_json(evaluation, run_dir / "evaluation.json")

            row = build_row(config, video_name, run, evaluation)
            rows.append(row)
            print(f"  ids={row['num_ids']}  interior_births/min={row['interior_births_per_min']}  "
                  f"fps={row['fps_end_to_end']}  idf1={row.get('idf1', 'n/a (no GT)')}")

    save_json(rows, args.output_dir / "summary.json")
    save_csv(rows, args.output_dir / "summary.csv")
    print(f"Saved summary to: {args.output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
