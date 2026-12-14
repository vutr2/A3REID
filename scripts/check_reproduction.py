import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import compute_sha256, load_json, now_iso, save_json

# Compares a (re-)run in results/ with the saved reference metrics of the official experiment
# (Colab Tesla T4, commit dbb492c). Strict checks decide the exit code; hardware-dependent numbers
# (FPS, memory) are only reported.

TRACKING_KEYS = ["idf1", "idp", "idr", "mota", "id_switches", "id_switches_per_min", "fragmentations",
                 "fp", "fn", "precision", "recall", "mostly_tracked", "mostly_lost", "num_gt_ids", "num_pred_ids"]
RUNS = ["baseline/cctv3", "baseline/square", "improved/cctv3", "improved/square"]


def collect(results_dir: Path, tracks_dir: Path | None) -> dict:
    data = {"runs": {}, "reid": {}, "benchmark": {}}

    for run in RUNS:
        run_json = results_dir / run / "run.json"
        if not run_json.is_file():
            continue
        record = load_json(run_json)
        entry = {
            "num_ids": record["track_stats"]["num_ids"],
            "num_boxes": record["track_stats"]["num_boxes"],
            "frames_processed": record["frames_processed"],
            "video_sha256": record["video_sha256"],
            "detector_sha256": record["detector_sha256"],
            "device": record["device"],
        }
        tracks = (tracks_dir or results_dir) / run / "tracks.txt"
        if tracks.is_file():
            entry["tracks_sha256"] = compute_sha256(tracks)

        evaluation = results_dir / run / "evaluation.json"
        if evaluation.is_file():
            tracking = load_json(evaluation)["tracking"]
            entry["tracking"] = {key: tracking[key] for key in TRACKING_KEYS}
            entry["detection"] = {key: load_json(evaluation)["detection"][key] for key in ["precision", "recall", "f1"]}
        data["runs"][run] = entry

    reid = results_dir / "reid_evaluation.json"
    if reid.is_file():
        for row in load_json(reid):
            data["reid"][f"{row['video']}/{row['model']}"] = {key: row[key] for key in ["rank1", "rank5", "mAP", "num_crops"]}

    benchmark = results_dir / "benchmarks" / "benchmark.json"
    if benchmark.is_file():
        record = load_json(benchmark)
        data["benchmark_system"] = {"gpu": record["system"]["gpu"]["name"], "cpu": record["system"]["cpu"]}
        for row in record["results"]:
            data["benchmark"][f"{row['config']}/{row['video']}"] = {
                "fps_mean": row["fps_end_to_end"]["mean"], "fps_std": row["fps_end_to_end"]["std"],
                "latency_ms_mean": row["latency_ms"]["total"]["mean"], "repeats": row["repeats"],
            }
    return data


def compare(reference: dict, current: dict, corrections: dict, fps_tolerance: float) -> dict:
    report = {"strict": [], "known_corrections": [], "informative": [], "missing": []}

    def add(kind: str, name: str, expected, actual, ok: bool) -> None:
        report[kind].append({"check": name, "reference": expected, "current": actual, "ok": ok})

    for run, ref in reference["runs"].items():
        cur = current["runs"].get(run)
        if cur is None:
            report["missing"].append(run)
            continue

        for key in ["video_sha256", "detector_sha256", "frames_processed"]:
            add("strict", f"{run}.{key}", ref[key], cur[key], ref[key] == cur[key])

        # Bit-identical tracks are expected on the same hardware / software stack only
        same_stack = ref["device"].split(":")[0] == cur["device"].split(":")[0]
        kind = "strict" if same_stack else "informative"
        for key in ["num_ids", "num_boxes", "tracks_sha256"]:
            if key in ref and key in cur:
                add(kind, f"{run}.{key}", ref[key], cur[key], ref[key] == cur[key])

        for section in ["tracking", "detection"]:
            for key, expected in ref.get(section, {}).items():
                actual = cur.get(section, {}).get(key)
                name = f"{run}.{section}.{key}"
                if name in corrections:
                    fixed = corrections[name]["corrected"]
                    add("known_corrections", name, {"original": expected, "corrected": fixed}, actual,
                        actual is not None and abs(actual - fixed) <= 1e-4)
                    continue
                ok = actual is not None and abs(actual - expected) <= 1e-4
                add(kind, name, expected, actual, ok)

    for name, ref in reference.get("reid", {}).items():
        cur = current["reid"].get(name)
        if cur is None:
            report["missing"].append(f"reid/{name}")
            continue
        for key in ["rank1", "mAP"]:
            add("informative", f"reid.{name}.{key}", ref[key], cur[key], abs(ref[key] - cur[key]) <= 0.01)

    for name, ref in reference.get("benchmark", {}).items():
        cur = current["benchmark"].get(name)
        if cur is None:
            report["missing"].append(f"benchmark/{name}")
            continue
        ratio = cur["fps_mean"] / ref["fps_mean"] if ref["fps_mean"] else 0.0
        add("informative", f"benchmark.{name}.fps_mean", ref["fps_mean"], cur["fps_mean"],
            abs(ratio - 1) <= fps_tolerance)

    report["strict_ok"] = all(row["ok"] for row in report["strict"] + report["known_corrections"])
    return report


def main():
    parser = argparse.ArgumentParser(description="Compare results/ with the saved reference metrics")
    parser.add_argument("--reference", type=Path, default=PROJECT_ROOT / "reproducibility" / "reference_metrics.json")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--write-reference", type=Path, default=None,
                        help="build the reference from this results folder instead of checking")
    parser.add_argument("--tracks-dir", type=Path, default=None, help="where tracks.txt live (default: same folder)")
    parser.add_argument("--fps-tolerance", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "audit" / "reproduction_check.json")
    args = parser.parse_args()

    if args.write_reference is not None:
        if args.reference.is_file():
            raise FileExistsError(f"{args.reference} exists; reference metrics are never overwritten")
        reference = collect(args.write_reference, args.tracks_dir)
        reference["created_at"] = now_iso()
        reference["source"] = str(args.write_reference)
        save_json(reference, args.reference)
        print(f"Saved reference: {args.reference}")
        return

    reference = load_json(args.reference)
    current = collect(args.results_dir, args.tracks_dir)
    report = compare(reference, current, reference.get("known_corrections", {}), args.fps_tolerance)
    report["created_at"] = now_iso()
    save_json(report, args.output)

    for kind in ["strict", "known_corrections", "informative"]:
        rows = report[kind]
        failed = [row for row in rows if not row["ok"]]
        print(f"{kind}: {len(rows) - len(failed)}/{len(rows)} ok")
        for row in failed:
            print(f"  DIFF {row['check']}: reference={row['reference']} current={row['current']}")
    if report["missing"]:
        print(f"missing in current results: {report['missing']}")
    print(f"Saved: {args.output}")
    sys.exit(0 if report["strict_ok"] and not report["missing"] else 1)


if __name__ == "__main__":
    main()
