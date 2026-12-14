import argparse
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_video_path, load_config, load_dataset
from src.pipeline import run_pipeline
from src.utils import get_system_info, now_iso, save_json


def mean_std(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "std": None}
    return {
        "mean": round(statistics.mean(values), 2),
        "std": round(statistics.stdev(values), 2) if len(values) > 1 else 0.0,
    }


def benchmark(config_path: str, video_name: str, num_frames: int, repeats: int, output_dir: Path) -> dict:
    config = load_config(config_path)
    dataset = load_dataset()
    runs = []

    for repeat in range(repeats):
        print(f"  [{config['name']}] {video_name} repeat {repeat + 1}/{repeats}")
        report = run_pipeline(
            get_video_path(dataset, video_name),
            config,
            output_dir / "runs" / config["name"] / video_name / f"repeat_{repeat}",
            max_frames=num_frames,
            warmup_frames=20,
        )
        runs.append(report["performance"])

    stages = runs[0]["stages"].keys()
    return {
        "config": config["name"],
        "video": video_name,
        "frames_per_run": num_frames,
        "repeats": repeats,
        "fps_end_to_end": mean_std([r["fps_end_to_end"] for r in runs]),
        "latency_ms": {stage: mean_std([r["stages"][stage]["mean_ms"] for r in runs]) for stage in stages},
        "latency_p95_ms": mean_std([r["stages"]["total"]["p95_ms"] for r in runs]),
        "cpu_percent": mean_std([r["cpu_percent_mean"] for r in runs]),
        "rss_mb_peak": mean_std([r["rss_mb_peak"] for r in runs]),
        "gpu_backend": runs[0]["gpu_backend"],
        "gpu_util_percent": mean_std([r["gpu_util_percent_mean"] for r in runs]),
        "gpu_memory_mb_peak": mean_std([r["gpu_memory_mb_peak"] for r in runs]),
        # Memory held by this process on the GPU (PyTorch allocator), unlike gpu_memory_mb_peak which is system-wide
        "torch_gpu_memory_mb": mean_std([r.get("torch_cuda_max_allocated_mb", r.get("torch_mps_driver_allocated_mb"))
                                         for r in runs]),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure FPS, latency, CPU / GPU usage and memory")
    parser.add_argument("--configs", nargs="+", default=["configs/baseline.yaml", "configs/improved.yaml"])
    parser.add_argument("--videos", nargs="+", default=["cctv3", "square"])
    parser.add_argument("--num-frames", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "benchmarks")
    args = parser.parse_args()

    results = []
    for config_path in args.configs:
        for video_name in args.videos:
            results.append(benchmark(config_path, video_name, args.num_frames, args.repeats, args.output_dir))
            fps = results[-1]["fps_end_to_end"]
            print(f"  -> {fps['mean']} +- {fps['std']} FPS")

    save_json({
        "created_at": now_iso(),
        "note": "Close other heavy programs while benchmarking; values are mean +- std over repeats.",
        "system": get_system_info(),
        "results": results,
    }, args.output_dir / "benchmark.json")
    print(f"Saved benchmark to: {args.output_dir / 'benchmark.json'}")


if __name__ == "__main__":
    main()
