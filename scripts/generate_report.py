import argparse
import re
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.failure_analysis import intersection_over_area
from src.mot_io import group_by_frame, read_mot
from src.utils import history_stamp, load_json, move_to_history

RESULTS = PROJECT_ROOT / "results"
STAMP = history_stamp()


def read_if_exists(path: Path) -> dict | list | None:
    return load_json(path) if path.is_file() else None


def markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    # columns = [(key in row, header)]
    lines = ["| " + " | ".join(header for _, header in columns) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        values = [row.get(key) for key, _ in columns]
        lines.append("| " + " | ".join("–" if v is None else str(v) for v in values) + " |")
    return "\n".join(lines)


def scene_statistics(tracks_path: Path, video: str) -> dict:
    # Describes the data through the detections of the final config: density, person size, occlusion
    frames = group_by_frame(read_mot(tracks_path))
    heights = np.asarray([t.bbox[3] - t.bbox[1] for boxes in frames.values() for t in boxes])
    occluded = total = 0

    for boxes in frames.values():
        for track in boxes:
            total += 1
            if any(intersection_over_area(track.bbox, other.bbox) >= 0.3 for other in boxes if other is not track):
                occluded += 1

    counts = np.asarray([len(boxes) for boxes in frames.values()])
    return {
        "video": video,
        "people_per_frame_mean": round(float(counts.mean()), 1),
        "people_per_frame_max": int(counts.max()),
        "height_px_p10": round(float(np.percentile(heights, 10)), 1),
        "height_px_median": round(float(np.median(heights)), 1),
        "height_px_p90": round(float(np.percentile(heights, 90)), 1),
        "share_below_50px": round(float((heights < 50).mean()), 3),
        "share_occluded_30": round(occluded / total, 3),
    }


def collect_runs(group_dir: Path) -> list[dict]:
    # One row per results/<group>/<experiment>/<video> (or results/<config>/<video>) folder
    rows = []

    for run_path in sorted(group_dir.rglob("run.json")):
        if "runs" in run_path.parts:  # benchmark repeats
            continue

        run_dir = run_path.parent
        run = load_json(run_path)
        failures = read_if_exists(run_dir / "failures.json")
        evaluation = read_if_exists(run_dir / "evaluation.json")
        stats, performance = run["track_stats"], run["performance"]

        row = {
            "name": run["config_name"],
            "video": Path(run["video"]).stem,
            "frames": run["frames_processed"],
            "ids": stats["num_ids"],
            "ids_per_min": stats["ids_per_min"],
            "boxes_per_frame": stats["boxes_per_frame"],
            "track_sec_median": stats["track_length_sec_median"],
            "short_tracks": stats["short_tracks"],
            "fps": performance["fps_end_to_end"],
            "run_dir": run_dir,
        }

        if failures is not None:
            row["proxy_switches"] = failures["num_events"] if failures["source"] == "proxy" else None
            row["proxy_switches_per_min"] = failures["events_per_min"] if failures["source"] == "proxy" else None
            row["causes"] = failures["cause_counts"]
            row["images"] = failures["images"]

        if evaluation is not None:
            tracking = evaluation["tracking"]
            row.update({
                "idf1": tracking["idf1"],
                "mota": tracking["mota"],
                "idsw": tracking["id_switches"],
                "idsw_per_min": tracking["id_switches_per_min"],
                "precision": evaluation["detection"]["precision"],
                "recall": evaluation["detection"]["recall"],
                "gt_ids": tracking["num_gt_ids"],
                "pred_ids": tracking["num_pred_ids"],
            })
        rows.append(row)

    return rows


def plot_ablation(rows: list[dict], output_path: Path, title: str) -> None:
    videos = sorted({row["video"] for row in rows})
    fig, axes = plt.subplots(1, len(videos), figsize=(5.5 * len(videos), 3.6), squeeze=False)

    for ax, video in zip(axes[0], videos):
        video_rows = [row for row in rows if row["video"] == video]
        names = [row["name"] for row in video_rows]
        switches = [row.get("proxy_switches_per_min") or 0 for row in video_rows]

        ax.bar(range(len(names)), switches, color="#4C72B0")
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("probable ID switches / min", color="#4C72B0")
        ax.set_title(f"{title} – {video}", fontsize=10)

        fps_axis = ax.twinx()
        fps_axis.plot(range(len(names)), [row["fps"] for row in video_rows], "o-", color="#DD8452")
        fps_axis.set_ylabel("FPS (indicative)", color="#DD8452")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_causes(rows: list[dict], output_path: Path) -> None:
    rows = [row for row in rows if row.get("causes")]
    if not rows:
        return

    causes = list(rows[0]["causes"])
    labels = [f"{row['name']}\n{row['video']}" for row in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bottom = [0] * len(rows)

    for cause in causes:
        values = [row["causes"][cause] for row in rows]
        ax.bar(labels, values, bottom=bottom, label=cause)
        bottom = [b + v for b, v in zip(bottom, values)]

    ax.set_ylabel("number of events")
    ax.set_title("Probable ID switches by cause (rule-based)", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def default_tag() -> str:
    # e.g. "tesla_t4" / "apple_m5": the hardware the final runs were made on
    for run_path in sorted((RESULTS / "improved").glob("*/run.json")):
        name = load_json(run_path)["system"]["gpu"]["name"]
        words = re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()
        return "_".join(words[:2]) or "local"
    return "local"


def save_figure_keeping_history(figure_function, rows: list[dict], path: Path, title: str | None = None) -> None:
    # Draw into a temporary file, keep the old figure in history/ if the new one differs
    temporary = path.with_suffix(".new.png")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    figure_function(rows, temporary, title) if title else figure_function(rows, temporary)

    if path.is_file() and path.read_bytes() == temporary.read_bytes():
        temporary.unlink()
        return
    move_to_history(path, path.parent / "history" / STAMP)
    temporary.replace(path)


def export_artifacts(output_dir: Path) -> dict:
    # results/ is not committed (large, regenerable, private tracks); copy the small raw files that back every
    # number in the report. Nothing is ever deleted: identical files are skipped, a differing file is moved
    # to <output_dir>/history/<timestamp>/ before the new one is written.
    patterns = ["**/run.json", "**/config.yaml", "**/tracker.yaml", "**/failures.json", "**/evaluation.json",
                "**/summary.json", "**/summary.csv", "**/benchmark.json", "**/*.md", "**/*.log",
                "**/metrics_crosscheck.json", "**/reproduction_check.json", "**/annotation_bias.json", "reid_evaluation.json",
                "dataset_analysis/*.json", "dataset_analysis/*.txt"]
    counts = {"copied": 0, "unchanged": 0, "replaced_kept_in_history": 0}

    for pattern in patterns:
        for source in sorted(RESULTS.glob(pattern)):
            # never export images, raw tracks, or internal audit notes kept outside the repository
            if (not source.is_file() or source.suffix == ".jpg" or source.name in {"tracks.txt", "FINAL_AUDIT.md"}
                    or "report_history" in source.parts):
                continue
            target = output_dir / source.relative_to(RESULTS)

            if target.is_file():
                if target.read_bytes() == source.read_bytes():
                    counts["unchanged"] += 1
                    continue
                history = output_dir / "history" / STAMP / source.relative_to(RESULTS).parent
                move_to_history(target, history)
                counts["replaced_kept_in_history"] += 1
            else:
                counts["copied"] += 1

            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return counts


def main():
    parser = argparse.ArgumentParser(description="Build tables and figures for the report (never deletes anything)")
    parser.add_argument("--tag", default=None, help="name of this result set, e.g. colab_t4 (default: GPU name)")
    args = parser.parse_args()

    tag = args.tag or default_tag()
    args.assets_dir = PROJECT_ROOT / "docs" / "assets" / tag
    sections = [f"# Measured results – `{tag}` (generated by `scripts/generate_report.py` from `results/`)", ""]

    # 1. Data
    dataset = read_if_exists(RESULTS / "dataset_analysis" / "dataset_summary.json")
    if dataset:
        sections += ["## Data", markdown_table(dataset["videos"], [
            ("filename", "video"), ("width", "W"), ("height", "H"), ("fps", "FPS"),
            ("frame_count", "frames"), ("duration_sec", "seconds"), ("size_mb", "MB"),
        ]), ""]

    # Same detector (YOLO26s, 1280 px) for both videos: improved run if it exists, else ablation e2
    scene_rows = []
    for video in ["cctv3", "square"]:
        for source in [RESULTS / "improved" / video, RESULTS / "experiments" / "e2_imgsz_1280" / video]:
            if (source / "tracks.txt").is_file() and (source / "run.json").is_file():
                row = scene_statistics(source / "tracks.txt", video)
                row["source"] = source.relative_to(RESULTS).as_posix()
                scene_rows.append(row)
                break
    if scene_rows:
        sections += ["### Scene statistics (YOLO26s 1280 px boxes after tracking)", markdown_table(scene_rows, [
            ("video", "video"), ("source", "source"), ("people_per_frame_mean", "people/frame (mean)"), ("people_per_frame_max", "max"),
            ("height_px_p10", "height p10 (px)"), ("height_px_median", "height median"), ("height_px_p90", "height p90"),
            ("share_below_50px", "share < 50 px"), ("share_occluded_30", "share occluded ≥ 30 %"),
        ]), ""]

    # 2. Detector comparison
    detectors = read_if_exists(RESULTS / "detector_comparison" / "summary.json")
    if detectors:
        columns = [("video", "video"), ("detector", "detector"), ("latency_ms_mean", "ms/frame"),
                   ("boxes_per_frame@0.1", "box/frame @0.1"), ("boxes_per_frame@0.25", "box/frame @0.25"),
                   ("boxes_per_frame@0.5", "box/frame @0.5"), ("box_height_px_median@0.25", "box height (px)")]
        if any("precision@0.25" in row for row in detectors["rows"]):
            columns += [("precision@0.25", "P @0.25"), ("recall@0.25", "R @0.25")]
        sections += [f"## So sánh detector ({detectors['device']})", markdown_table(detectors["rows"], columns), ""]

    # 3. Ablation, tuning, baseline vs improved
    columns = [("name", "config"), ("video", "video"), ("ids", "IDs"), ("ids_per_min", "IDs/min"),
               ("proxy_switches_per_min", "proxy ID switches/min"), ("track_sec_median", "track length (s, median)"),
               ("boxes_per_frame", "box/frame"), ("fps", "FPS*")]
    gt_columns = [("idf1", "IDF1"), ("mota", "MOTA"), ("idsw", "IDSW"), ("idsw_per_min", "IDSW/min"),
                  ("precision", "P"), ("recall", "R"), ("gt_ids", "GT IDs"), ("pred_ids", "predicted IDs")]

    for folder, title in [("experiments", "Ablation (cumulative)"), ("tuning", "Tracker tuning on cctv3 (dev)")]:
        rows = collect_runs(RESULTS / folder) if (RESULTS / folder).is_dir() else []
        if rows:
            save_figure_keeping_history(plot_ablation, rows, args.assets_dir / f"{folder}.png", title)
            sections += [f"## {title}", f"![{folder}](assets/{tag}/{folder}.png)", "",
                         markdown_table(rows, columns + (gt_columns if any("idf1" in r for r in rows) else [])), ""]

    final_rows = []
    for config in ["baseline", "improved", "improved_reid"]:
        if (RESULTS / config).is_dir():
            final_rows += collect_runs(RESULTS / config)

    if final_rows:
        save_figure_keeping_history(plot_causes, final_rows, args.assets_dir / "failure_causes.png")
        has_gt = any("idf1" in r for r in final_rows)
        # Person crops stay in results/ (git-ignored, private CCTV data); only their local paths are listed
        images = [f"`results/{r['name']}/{r['video']}/failures/{name}`" for r in final_rows for name in r.get("images", [])[:3]]
        sections += ["## Baseline, Improved, Improved+ReID (whole videos, frozen configurations)", markdown_table(final_rows, columns + (gt_columns if has_gt else [])), "",
                     "### ID-switch causes", f"![causes](assets/{tag}/failure_causes.png)", "",
                     markdown_table([{"name": r["name"], "video": r["video"], **r.get("causes", {})} for r in final_rows],
                                    [("name", "config"), ("video", "video")] + [(c, c) for c in final_rows[0].get("causes", {})]),
                     "", "### ID-switch images (kept locally only, not committed: private CCTV data)",
                     *[f"- {i}" for i in images], ""]

    # 4. ReID metrics (only with ground truth)
    reid = read_if_exists(RESULTS / "reid_evaluation.json")
    if reid:
        sections += ["## ReID (Rank-1 / mAP on GT crops)", markdown_table(reid, [
            ("video", "video"), ("model", "model"), ("rank1", "Rank-1"), ("rank5", "Rank-5"), ("mAP", "mAP"),
            ("num_crops", "crops"), ("num_identities", "people")]), ""]

    # 5. Benchmark
    benchmark = read_if_exists(RESULTS / "benchmarks" / "benchmark.json")
    if benchmark:
        rows = []
        for result in benchmark["results"]:
            def fmt(value: dict) -> str:
                return "–" if value["mean"] is None else f"{value['mean']} ± {value['std']}"
            rows.append({
                "config": result["config"], "video": result["video"],
                "fps": fmt(result["fps_end_to_end"]), "total_ms": fmt(result["latency_ms"]["total"]),
                "inference_ms": fmt(result["latency_ms"]["inference"]), "tracking_ms": fmt(result["latency_ms"]["tracking"]),
                "p95": fmt(result["latency_p95_ms"]), "cpu": fmt(result["cpu_percent"]),
                "gpu": fmt(result["gpu_util_percent"]), "rss": fmt(result["rss_mb_peak"]),
                "gpu_mem": fmt(result["gpu_memory_mb_peak"]),
                "torch_mem": fmt(result["torch_gpu_memory_mb"]),
            })
        system = benchmark["system"]
        sections += [
            "## Performance", f"Machine: {system['machine']} – {system['cpu']} ({system['cpu_cores_physical']} physical cores), "
            f"RAM {system['ram_gb']} GB, GPU {system['gpu']['name']}, {system['os']}, Python {system['python']}, "
            f"torch {system['packages']['torch']}, ultralytics {system['packages']['ultralytics']}, "
            f"onnxruntime {system['packages']['onnxruntime']}. "
            f"{benchmark['results'][0]['frames_per_run']} frames per run × {benchmark['results'][0]['repeats']} runs, 20 warm-up frames excluded.",
            "", markdown_table(rows, [
                ("config", "config"), ("video", "video"), ("fps", "FPS"), ("total_ms", "ms/frame"),
                ("inference_ms", "YOLO ms"), ("tracking_ms", "tracker+ReID ms"), ("p95", "p95 ms"),
                ("cpu", "CPU %"), ("gpu", "GPU %"), ("rss", "RAM MB"), ("torch_mem", "GPU mem (process) MB"),
                ("gpu_mem", "GPU mem (system-wide) MB")]),
            "", "CPU % is per core (100 % = 1 core). GPU % and system-wide GPU memory: `ioreg` (Apple) or NVML "
            "(NVIDIA). GPU mem (process): PyTorch allocator memory (MPS driver / CUDA max allocated). "
            "On Apple Silicon the GPU shares RAM with the CPU.", ""]

    if benchmark:
        sections += ["*FPS in the ablation / tuning / whole-video tables is indicative only (single runs; ablation and tuning "
                     "jobs ran in parallel); the official performance figures are in the Performance table.*", ""]
    else:
        sections += ["*FPS\\*: one run per row. Ablation / tuning jobs ran in parallel, which affects FPS; "
                     "baseline / improved ran sequentially but only once. No standard benchmark has been run yet "
                     "(`scripts/run_benchmark.py`, 3 repetitions).*", ""]

    counts = export_artifacts(PROJECT_ROOT / "docs" / "artifacts" / tag)
    print(f"docs/artifacts/{tag}: {counts} (tracks.txt and images are never exported)")

    output_path = PROJECT_ROOT / "docs" / f"results_{tag}.md"
    text = "\n".join(sections)
    if not output_path.is_file() or output_path.read_text(encoding="utf-8") != text:
        # older generated tables are kept locally (results/ is not committed), never deleted
        move_to_history(output_path, RESULTS / "report_history" / STAMP)
        output_path.write_text(text, encoding="utf-8")
    print(f"Saved: {output_path} and figures in {args.assets_dir}")


if __name__ == "__main__":
    main()
