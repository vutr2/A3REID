import hashlib
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    # Relative paths in configs are relative to the project root, not the current directory
    path = Path(path)

    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def set_seed(seed: int = 0) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError(f"Seed must be a non-negative integer, got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(device: str = "auto") -> str:
    if device != "auto":
        return device

    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_sha256(file_path: str | Path) -> str:
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    hasher = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)

            if not chunk:
                break
            hasher.update(chunk)

    return hasher.hexdigest()


def save_json(data: dict | list, output_path: str | Path) -> None:
    path = Path(output_path)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False, allow_nan=False)


def load_json(input_path: str | Path) -> dict | list:
    path = Path(input_path)

    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_command(command: list[str]) -> str:
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        return output.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def get_cpu_name() -> str:
    if platform.system() == "Darwin":
        name = _run_command(["sysctl", "-n", "machdep.cpu.brand_string"])
        if name:
            return name

    if platform.system() == "Linux" and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()

    return platform.processor() or "unknown"


def get_gpu_info() -> dict:
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        info = {
            "name": properties.name,
            "memory_gb": round(properties.total_memory / 1024 ** 3, 2),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "driver_version": "unknown",
        }

        try:
            import pynvml

            pynvml.nvmlInit()
            info["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
            pynvml.nvmlShutdown()
        except Exception:
            pass
        return info

    if torch.backends.mps.is_available():
        # Apple Silicon: the GPU is integrated and shares the unified memory with the CPU
        profile = _run_command(["system_profiler", "SPDisplaysDataType"])
        cores = next((line.split(":", 1)[1].strip() for line in profile.splitlines()
                      if "Total Number of Cores" in line), "unknown")
        return {
            "name": f"{get_cpu_name()} integrated GPU, {cores} cores (Metal / MPS)",
            "memory_gb": "shared with system RAM",
            "cuda_version": None,
            "driver_version": f"Metal (macOS {platform.mac_ver()[0]})",
        }

    return {"name": "none", "memory_gb": None, "cuda_version": None, "driver_version": None}


def get_package_versions(packages: list[str]) -> dict:
    versions = {}

    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def get_system_info() -> dict:
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.platform()})",
        "machine": _run_command(["sysctl", "-n", "hw.model"]) if platform.system() == "Darwin" else platform.machine(),
        "macos_version": platform.mac_ver()[0] or None,
        "cpu": get_cpu_name(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 2),
        "gpu": get_gpu_info(),
        "python": platform.python_version(),
        "packages": get_package_versions([
            "torch", "torchvision", "ultralytics", "opencv-python",
            "numpy", "scipy", "onnxruntime", "lap"
        ]),
    }
