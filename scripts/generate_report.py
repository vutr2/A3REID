import argparse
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
from src.utils import load_json, now_iso

RESULTS = PROJECT_ROOT / "results"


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


def copy_failure_images(rows: list[dict], output_dir: Path, per_run: int) -> list[str]:
    shutil.rmtree(output_dir, ignore_errors=True)
    copied = []

    for row in rows:
        for name in row.get("images", [])[:per_run]:
            source = row["run_dir"] / "failures" / name
            target = output_dir / f"{row['name']}_{row['video']}_{name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, target)
            copied.append(target.relative_to(PROJECT_ROOT / "docs").as_posix())

    return copied


def export_artifacts(output_dir: Path) -> int:
    # results/ is not committed (large, regenerable); keep the small raw files that back every number in the report
    patterns = ["**/run.json", "**/config.yaml", "**/tracker.yaml", "**/failures.json", "**/evaluation.json",
                "**/summary.json", "**/summary.csv", "**/benchmark.json", "**/*.md", "**/*.txt", "**/*.log",
                "reid_evaluation.json", "dataset_analysis/*.json"]
    skip = {"tracks.txt"}
    shutil.rmtree(output_dir, ignore_errors=True)
    count = 0

    for pattern in patterns:
        for source in RESULTS.glob(pattern):
            if source.name in skip or not source.is_file():
                continue
            target = output_dir / source.relative_to(RESULTS)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, target)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Build tables and figures for docs/report.md")
    parser.add_argument("--assets-dir", type=Path, default=PROJECT_ROOT / "docs" / "assets")
    parser.add_argument("--images-per-run", type=int, default=3)
    args = parser.parse_args()

    sections = [f"# Kết quả đo (tự sinh bởi `scripts/generate_report.py`, {now_iso()})", ""]

    # 1. Data
    dataset = read_if_exists(RESULTS / "dataset_analysis" / "dataset_summary.json")
    if dataset:
        sections += ["## Dữ liệu", markdown_table(dataset["videos"], [
            ("filename", "video"), ("width", "W"), ("height", "H"), ("fps", "FPS"),
            ("frame_count", "frames"), ("duration_sec", "giây"), ("size_mb", "MB"),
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
        sections += ["### Đặc điểm cảnh (box YOLO26s 1280 px sau tracking)", markdown_table(scene_rows, [
            ("video", "video"), ("source", "nguồn"), ("people_per_frame_mean", "người/frame (TB)"), ("people_per_frame_max", "max"),
            ("height_px_p10", "cao p10 (px)"), ("height_px_median", "cao median"), ("height_px_p90", "cao p90"),
            ("share_below_50px", "tỉ lệ < 50 px"), ("share_occluded_30", "tỉ lệ bị che ≥ 30 %"),
        ]), ""]

    # 2. Detector comparison
    detectors = read_if_exists(RESULTS / "detector_comparison" / "summary.json")
    if detectors:
        columns = [("video", "video"), ("detector", "detector"), ("latency_ms_mean", "ms/frame"),
                   ("boxes_per_frame@0.1", "box/frame @0.1"), ("boxes_per_frame@0.25", "box/frame @0.25"),
                   ("boxes_per_frame@0.5", "box/frame @0.5"), ("box_height_px_median@0.25", "chiều cao box (px)")]
        if any("precision@0.25" in row for row in detectors["rows"]):
            columns += [("precision@0.25", "P @0.25"), ("recall@0.25", "R @0.25")]
        sections += [f"## So sánh detector ({detectors['device']})", markdown_table(detectors["rows"], columns), ""]

    # 3. Ablation, tuning, baseline vs improved
    columns = [("name", "cấu hình"), ("video", "video"), ("ids", "số ID"), ("ids_per_min", "ID/phút"),
               ("proxy_switches_per_min", "ID switch ước tính/phút"), ("track_sec_median", "độ dài track (s, median)"),
               ("boxes_per_frame", "box/frame"), ("fps", "FPS*")]
    gt_columns = [("idf1", "IDF1"), ("mota", "MOTA"), ("idsw", "IDSW"), ("idsw_per_min", "IDSW/phút"),
                  ("precision", "P"), ("recall", "R"), ("gt_ids", "ID GT"), ("pred_ids", "ID dự đoán")]

    for folder, title in [("experiments", "Ablation (cộng dồn)"), ("tuning", "Tinh chỉnh tracker trên cctv3 (dev)")]:
        rows = collect_runs(RESULTS / folder) if (RESULTS / folder).is_dir() else []
        if rows:
            plot_ablation(rows, args.assets_dir / f"{folder}.png", title)
            sections += [f"## {title}", f"![{folder}](assets/{folder}.png)", "",
                         markdown_table(rows, columns + (gt_columns if any("idf1" in r for r in rows) else [])), ""]

    final_rows = []
    for config in ["baseline", "improved", "improved_reid"]:
        if (RESULTS / config).is_dir():
            final_rows += collect_runs(RESULTS / config)

    if final_rows:
        plot_causes(final_rows, args.assets_dir / "failure_causes.png")
        images = copy_failure_images(final_rows, args.assets_dir / "failures", args.images_per_run)
        has_gt = any("idf1" in r for r in final_rows)
        sections += ["## Baseline, Improved, Improved+ReID (toàn bộ video, cấu hình đã đóng băng)", markdown_table(final_rows, columns + (gt_columns if has_gt else [])), "",
                     "### Nguyên nhân ID switch", "![causes](assets/failure_causes.png)", "",
                     markdown_table([{"name": r["name"], "video": r["video"], **r.get("causes", {})} for r in final_rows],
                                    [("name", "cấu hình"), ("video", "video")] + [(c, c) for c in final_rows[0].get("causes", {})]),
                     "", "### Ảnh ID switch", *[f"![{Path(i).stem}]({i})" for i in images], ""]

    # 4. ReID metrics (only with ground truth)
    reid = read_if_exists(RESULTS / "reid_evaluation.json")
    if reid:
        sections += ["## ReID (Rank-1 / mAP trên crop GT)", markdown_table(reid, [
            ("video", "video"), ("model", "model"), ("rank1", "Rank-1"), ("rank5", "Rank-5"), ("mAP", "mAP"),
            ("num_crops", "crops"), ("num_identities", "người")]), ""]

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
            "## Hiệu năng", f"Máy đo: {system['machine']} – {system['cpu']} ({system['cpu_cores_physical']} nhân), "
            f"RAM {system['ram_gb']} GB, GPU {system['gpu']['name']}, {system['os']}, Python {system['python']}, "
            f"torch {system['packages']['torch']}, ultralytics {system['packages']['ultralytics']}, "
            f"onnxruntime {system['packages']['onnxruntime']}. "
            f"{benchmark['results'][0]['frames_per_run']} frame/lần × {benchmark['results'][0]['repeats']} lần, bỏ 20 frame warm-up.",
            "", markdown_table(rows, [
                ("config", "cấu hình"), ("video", "video"), ("fps", "FPS"), ("total_ms", "ms/frame"),
                ("inference_ms", "YOLO ms"), ("tracking_ms", "tracker+ReID ms"), ("p95", "p95 ms"),
                ("cpu", "CPU %"), ("gpu", "GPU %"), ("rss", "RAM MB"), ("torch_mem", "GPU mem (process) MB"),
                ("gpu_mem", "GPU mem (toàn hệ thống) MB")]),
            "", "CPU % tính trên 1 nhân (100 % = 1 nhân). GPU % và GPU mem toàn hệ thống: `ioreg` (Apple) hoặc NVML "
            "(NVIDIA). GPU mem (process): bộ nhớ allocator của PyTorch (MPS driver / CUDA max allocated). "
            "Trên Apple Silicon, GPU dùng chung RAM với CPU.", ""]

    if benchmark:
        sections += ["*FPS trong bảng ablation / tuning chỉ để tham khảo (các thí nghiệm chạy song song); "
                     "số đo hiệu năng chính thức là bảng Hiệu năng.*", ""]
    else:
        sections += ["*FPS\*: một lần chạy cho mỗi dòng. Ablation / tuning chạy song song với nhau nên FPS bị ảnh hưởng; "
                     "baseline / improved chạy tuần tự nhưng chỉ 1 lần. Chưa chạy benchmark chuẩn "
                     "(`scripts/run_benchmark.py`, 3 lần lặp).*", ""]

    copied = export_artifacts(PROJECT_ROOT / "docs" / "artifacts")
    print(f"Copied {copied} raw result files to docs/artifacts (tracks.txt excluded, regenerate with the scripts)")

    output_path = PROJECT_ROOT / "docs" / "results.md"
    output_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Saved: {output_path} and figures in {args.assets_dir}")


if __name__ == "__main__":
    main()
