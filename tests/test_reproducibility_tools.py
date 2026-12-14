# Tests for the audit tooling: results are never silently overwritten, and the reproduction check
# separates strict mismatches, known corrections and hardware-dependent numbers.
import json

from scripts.check_reproduction import compare
from src.utils import load_json, write_json_keeping_history


def test_identical_json_is_not_rewritten(tmp_path):

    path = tmp_path / "evaluation.json"
    write_json_keeping_history({"idf1": 0.5}, path, tmp_path / "history" / "t1")

    assert write_json_keeping_history({"idf1": 0.5}, path, tmp_path / "history" / "t2") is False
    assert not (tmp_path / "history").exists()


def test_changed_json_keeps_previous_version(tmp_path):

    path = tmp_path / "evaluation.json"
    write_json_keeping_history({"id_switches": 66}, path, tmp_path / "history" / "t1")
    write_json_keeping_history({"id_switches": 67}, path, tmp_path / "history" / "t2")

    assert load_json(path) == {"id_switches": 67}
    assert load_json(tmp_path / "history" / "t2" / "evaluation.json") == {"id_switches": 66}


def make_results(id_switches: int, tracks_sha: str, device: str = "cuda:0", fps: float = 20.0) -> dict:
    return {
        "runs": {"baseline/cctv3": {
            "num_ids": 181, "num_boxes": 100, "frames_processed": 1283, "video_sha256": "v", "detector_sha256": "d",
            "device": device, "tracks_sha256": tracks_sha,
            "tracking": {"idf1": 0.4733, "id_switches": id_switches}, "detection": {"precision": 0.85},
        }},
        "reid": {"cctv3/m.onnx": {"rank1": 0.85, "mAP": 0.53}},
        "benchmark": {"baseline/cctv3": {"fps_mean": fps}},
    }


CORRECTION = {"baseline/cctv3.tracking.id_switches": {"original": 66, "corrected": 67}}


def test_known_correction_is_accepted():

    report = compare(make_results(66, "a"), make_results(67, "a"), CORRECTION, fps_tolerance=0.25)

    assert report["strict_ok"]
    assert report["known_corrections"][0]["ok"]


def test_unexpected_metric_change_fails_on_same_hardware():

    report = compare(make_results(66, "a"), make_results(70, "b"), CORRECTION, fps_tolerance=0.25)

    assert not report["strict_ok"]


def test_other_hardware_makes_track_differences_informative():

    report = compare(make_results(66, "a"), make_results(67, "b", device="mps"), CORRECTION, fps_tolerance=0.25)

    assert report["strict_ok"]
    assert any(row["check"].endswith("tracks_sha256") and not row["ok"] for row in report["informative"])


def test_fps_is_only_informative():

    report = compare(make_results(66, "a"), make_results(67, "a", fps=5.0), CORRECTION, fps_tolerance=0.25)

    assert report["strict_ok"]
    assert not next(row for row in report["informative"] if "fps" in row["check"])["ok"]
