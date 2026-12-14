import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics.utils.downloads import attempt_download_asset

from src.utils import compute_sha256, load_json, now_iso, save_json

# All weights are public Ultralytics release assets (AGPL-3.0), see docs/references.md
RELEASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
MODELS = {
    "detection": ["yolo11n.pt", "yolo11s.pt", "yolo26n.pt", "yolo26s.pt"],
    "reid": ["yolo26n-reid.onnx", "yolo26s-reid.onnx"],
}


def main():
    parser = argparse.ArgumentParser(description="Download detector and ReID weights into models/ and verify sha256")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    args = parser.parse_args()

    # The committed manifest is the reference: downloaded files must have exactly these checksums
    manifest_path = args.models_dir / "manifest.json"
    expected = load_json(manifest_path)["files"] if manifest_path.is_file() else {}
    manifest = {"downloaded_at": now_iso(), "release": RELEASE_URL, "files": {}}
    mismatches = []

    for folder, names in MODELS.items():
        for name in names:
            key = f"{folder}/{name}"
            path = args.models_dir / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)

            if not path.is_file():
                print(f"Downloading {name}")
                downloaded = Path(attempt_download_asset(str(path), release="v8.4.0"))
                if downloaded.resolve() != path.resolve():
                    downloaded.replace(path)

            sha256 = compute_sha256(path)
            manifest["files"][key] = {"url": f"{RELEASE_URL}/{name}", "size_bytes": path.stat().st_size, "sha256": sha256}

            status = "new"
            if key in expected:
                status = "OK" if expected[key]["sha256"] == sha256 else "MISMATCH"
                if status == "MISMATCH":
                    mismatches.append(key)
            print(f"  {key}  sha256={sha256[:16]}...  {status}")

    if mismatches:
        raise SystemExit(f"sha256 differs from {manifest_path} for: {mismatches} (wrong or changed release asset)")

    if not manifest_path.is_file():
        save_json(manifest, manifest_path)
        print(f"Saved manifest to: {manifest_path}")
    else:
        print(f"All files match {manifest_path} (manifest left unchanged)")


if __name__ == "__main__":
    main()
