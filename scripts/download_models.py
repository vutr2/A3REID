import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics.utils.downloads import attempt_download_asset

from src.utils import compute_sha256, now_iso, save_json

# All weights are public Ultralytics release assets (AGPL-3.0), see docs/references.md
RELEASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
MODELS = {
    "detection": ["yolo11n.pt", "yolo11s.pt", "yolo26n.pt", "yolo26s.pt"],
    "reid": ["yolo26n-reid.onnx", "yolo26s-reid.onnx"],
}


def main():
    parser = argparse.ArgumentParser(description="Download detector and ReID weights into models/")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    args = parser.parse_args()

    manifest = {"downloaded_at": now_iso(), "release": RELEASE_URL, "files": {}}

    for folder, names in MODELS.items():
        for name in names:
            path = args.models_dir / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)

            if not path.is_file():
                print(f"Downloading {name}")
                downloaded = Path(attempt_download_asset(str(path), release="v8.4.0"))
                if downloaded.resolve() != path.resolve():
                    downloaded.replace(path)

            manifest["files"][f"{folder}/{name}"] = {
                "url": f"{RELEASE_URL}/{name}",
                "size_bytes": path.stat().st_size,
                "sha256": compute_sha256(path),
            }
            print(f"  {folder}/{name}  sha256={manifest['files'][f'{folder}/{name}']['sha256'][:16]}...")

    save_json(manifest, args.models_dir / "manifest.json")
    print(f"Saved manifest to: {args.models_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
