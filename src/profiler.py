import platform
import re
import subprocess
import threading
import time

import numpy as np
import psutil
import torch


def read_apple_gpu_stats() -> dict | None:
    # Apple Silicon has no nvidia-smi; ioreg exposes the GPU utilisation without sudo
    try:
        output = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            capture_output=True, text=True, timeout=2, check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None

    utilization = re.search(r'"Device Utilization %"=(\d+)', output)
    memory = re.search(r'"In use system memory"=(\d+)', output)

    if utilization is None:
        return None
    return {
        "gpu_util_percent": float(utilization.group(1)),
        "gpu_memory_mb": int(memory.group(1)) / 1024 ** 2 if memory else None,
    }


class GPUSampler:
    def __init__(self):
        self.backend = "none"
        self.handle = None

        if torch.cuda.is_available():
            try:
                import pynvml

                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                self.backend = "nvml"
            except Exception:
                self.backend = "none"
        elif platform.system() == "Darwin" and read_apple_gpu_stats() is not None:
            self.backend = "ioreg"

    def sample(self) -> dict | None:
        if self.backend == "nvml":
            import pynvml

            utilization = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            return {"gpu_util_percent": float(utilization.gpu), "gpu_memory_mb": memory.used / 1024 ** 2}

        if self.backend == "ioreg":
            return read_apple_gpu_stats()
        return None


class Profiler:
    def __init__(self, sample_interval: float = 0.5):
        if sample_interval <= 0:
            raise ValueError(f"sample_interval must be > 0, got {sample_interval}")

        self.sample_interval = sample_interval
        self.process = psutil.Process()
        self.gpu = GPUSampler()

        self.frame_times: dict[str, list[float]] = {}
        self.frame_end_times: list[float] = []
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = None
        self._start_time = 0.0
        self._wall_time = 0.0

    def _monitor(self) -> None:
        self.process.cpu_percent(None)

        while not self._stop.wait(self.sample_interval):
            sample = {
                "cpu_percent": self.process.cpu_percent(None),
                "rss_mb": self.process.memory_info().rss / 1024 ** 2,
            }

            gpu = self.gpu.sample()
            if gpu is not None:
                sample.update(gpu)
            self.samples.append(sample)

    def start(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        self._stop.clear()
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._thread.start()
        self._start_time = time.perf_counter()

    def stop(self) -> None:
        self._wall_time = time.perf_counter() - self._start_time
        self._stop.set()

        if self._thread is not None:
            self._thread.join()

    def add_frame(self, stage_times_ms: dict[str, float]) -> None:
        for stage, value in stage_times_ms.items():
            self.frame_times.setdefault(stage, []).append(float(value))
        self.frame_end_times.append(time.perf_counter())

    def summary(self, warmup_frames: int = 0) -> dict:
        if "total" not in self.frame_times:
            raise ValueError("No frame was profiled, call add_frame() with a 'total' time")

        stages = {}
        for stage, values in self.frame_times.items():
            times = np.asarray(values[warmup_frames:] or values)
            stages[stage] = {
                "mean_ms": round(float(times.mean()), 2),
                "p50_ms": round(float(np.percentile(times, 50)), 2),
                "p95_ms": round(float(np.percentile(times, 95)), 2),
            }

        def column(key: str) -> np.ndarray:
            return np.asarray([s[key] for s in self.samples if s.get(key) is not None], dtype=np.float64)

        cpu, rss = column("cpu_percent"), column("rss_mb")
        gpu_util, gpu_memory = column("gpu_util_percent"), column("gpu_memory_mb")
        num_frames = len(self.frame_times["total"])

        # Throughput after warm-up (model loading and the first slow frames are excluded)
        measured = self.frame_end_times[warmup_frames:]
        elapsed = measured[-1] - measured[0] if len(measured) > 1 else 0.0
        fps_end_to_end = (len(measured) - 1) / elapsed if elapsed > 0 else 0.0

        summary = {
            "num_frames": num_frames,
            "warmup_frames": warmup_frames,
            "wall_time_sec": round(self._wall_time, 2),
            "fps_end_to_end": round(fps_end_to_end, 2),
            "fps_pipeline": round(1000 / stages["total"]["mean_ms"], 2),
            "stages": stages,
            "cpu_percent_mean": round(float(cpu.mean()), 1) if cpu.size else None,
            "rss_mb_peak": round(float(rss.max()), 1) if rss.size else None,
            "gpu_backend": self.gpu.backend,
            "gpu_util_percent_mean": round(float(gpu_util.mean()), 1) if gpu_util.size else None,
            "gpu_util_percent_max": round(float(gpu_util.max()), 1) if gpu_util.size else None,
            "gpu_memory_mb_peak": round(float(gpu_memory.max()), 1) if gpu_memory.size else None,
        }

        if torch.cuda.is_available():
            summary["torch_cuda_max_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        elif torch.backends.mps.is_available():
            summary["torch_mps_driver_allocated_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)

        return summary
