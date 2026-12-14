import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_gt_path, get_video_path, load_dataset, load_yaml
from src.evaluation import evaluate_run, load_ground_truth
from src.failure_analysis import analyze_failures, gt_switches_to_events
from src.mot_io import read_mot
from src.reid import evaluate_reid_model
from src.utils import history_stamp, load_json, move_to_history, save_json, write_json_keeping_history


def find_run_dirs(runs_dir: Path) -> list[Path]:
    # A run folder is any folder with run.json + tracks.txt (results/<experiment>/<video>/)
    return sorted(path.parent for path in runs_dir.rglob("run.json") if (path.parent / "tracks.txt").is_file())


def evaluate_run_dir(run_dir: Path, dataset: dict, max_images: int) -> dict:
    run = load_json(run_dir / "run.json")
    history_dir = run_dir / "history" / history_stamp()
    video_name = Path(run["video"]).stem
    pred = read_mot(run_dir / "tracks.txt")
    track_buffer = load_yaml(run_dir / "tracker.yaml").get("track_buffer", 30)

    fps = run["video_metadata"]["fps"]

    # 1. Ground-truth metrics (only if the video segment has been annotated)
    evaluation = evaluate_run(run_dir, get_gt_path(dataset, video_name))
    gt_events = None
    duration_min = run["frames_processed"] / fps / 60

    if evaluation is not None:
        write_json_keeping_history(evaluation, run_dir / "evaluation.json", history_dir)
        gt_events = gt_switches_to_events(evaluation["tracking"]["id_switch_events"], pred)
        start_frame, end_frame = evaluation["annotated_frames"]
        duration_min = (end_frame - start_frame) / fps / 60

    # 2. Failure cases: real ID switches if GT exists, otherwise probable ID switches (proxy)
    failures_dir = run_dir / "failures"
    move_to_history(failures_dir, history_dir)

    failures = analyze_failures(
        pred,
        get_video_path(dataset, video_name),
        fps=fps,
        track_buffer=track_buffer,
        output_dir=failures_dir,
        duration_min=duration_min,
        gt_events=gt_events,
        max_images=max_images,
    )
    if gt_events is not None:
        failures["id_switches_without_previous_box"] = evaluation["tracking"]["id_switches"] - len(gt_events)
    write_json_keeping_history(failures, run_dir / "failures.json", history_dir)

    return {"evaluation": evaluation, "failures": failures}


def evaluate_reid(dataset: dict, model_paths: list[str], output_path: Path) -> None:
    # Rank-1 / mAP of the ReID encoders on crops of annotated people (needs ground truth)
    results = []

    for video_name in dataset["videos"]:
        ground_truth = load_ground_truth(get_gt_path(dataset, video_name))
        if ground_truth is None:
            print(f"ReID: {video_name} has no ground truth, skipped")
            continue

        gt, _ = ground_truth
        video_path = get_video_path(dataset, video_name)
        fps = load_json(get_gt_path(dataset, video_name).parent / "manifest.json")["fps"]

        for model_path in model_paths:
            result = evaluate_reid_model(model_path, video_path, gt, fps)
            result["video"] = video_name
            results.append(result)
            print(f"ReID {video_name} {result['model']}: Rank-1={result['rank1']} mAP={result['mAP']} "
                  f"({result['num_crops']} crops, {result['num_identities']} people)")

    if results:
        history_dir = output_path.parent / "history" / history_stamp()
        write_json_keeping_history(results, output_path, history_dir)


def main():
    parser = argparse.ArgumentParser(description="Evaluate tracking runs and extract failure cases")
    parser.add_argument("--runs-dirs", type=Path, nargs="+", default=[
        PROJECT_ROOT / "results" / "baseline",
        PROJECT_ROOT / "results" / "improved",
        PROJECT_ROOT / "results" / "experiments",
        PROJECT_ROOT / "results" / "tuning",
    ])
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--reid-models", nargs="*",
                        default=["models/reid/yolo26n-reid.onnx", "models/reid/yolo26s-reid.onnx"])
    args = parser.parse_args()

    dataset = load_dataset()
    runs_dirs = [path.resolve() for path in args.runs_dirs]
    run_dirs = [run_dir for runs_dir in runs_dirs if runs_dir.is_dir() for run_dir in find_run_dirs(runs_dir)]

    if not run_dirs:
        raise FileNotFoundError(f"No runs found in: {args.runs_dirs}, run scripts/run_inference.py first")

    for run_dir in run_dirs:
        result = evaluate_run_dir(run_dir, dataset, args.max_images)
        failures = result["failures"]
        evaluation = result["evaluation"]

        line = (f"{run_dir.relative_to(PROJECT_ROOT)}: {failures['source']} switches={failures['num_events']} "
                f"({failures['events_per_min']}/min) causes={failures['cause_counts']}")
        if evaluation is not None:
            tracking = evaluation["tracking"]
            line += f" IDF1={tracking['idf1']} MOTA={tracking['mota']} IDSW={tracking['id_switches']}"
        print(line)

    if args.reid_models:
        evaluate_reid(dataset, args.reid_models, PROJECT_ROOT / "results" / "reid_evaluation.json")


if __name__ == "__main__":
    main()
