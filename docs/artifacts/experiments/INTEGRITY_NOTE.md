# Integrity note – ablation (results/experiments)

- 14:45–15:25 (2026-12-14, +07): `scripts/run_experiments.py` ran the cumulative ablation e0..e5 on both videos.
- Completed on **square (held-out test video) before the final config was frozen**: e0_baseline, e1_detector_s,
  e2_imgsz_1280, e3_botsort. These are *early test-set experiments*. Their outputs (number of IDs, box sizes) were
  looked at during development; they were **not** used to choose any hyper-parameter (all tuning: results/tuning, cctv3 only).
- 15:25: the process was stopped by hand (kill) while running **e4_botsort_reid on square**, to stop further test-set
  exposure before the freeze. `e4_botsort_reid/square/` is incomplete (config.yaml + tracker.yaml only, no tracks) and is
  kept as-is. e5_reid_buffer was never started. `summary.csv/json` was not written by this run (it is written at the end);
  per-run `run.json` files are the raw results.
- Full console log: run_log.txt (stdout was buffered, so it holds mainly OpenCV/H.264 decoder messages).

# Held-out run (results/baseline, results/improved) – stopped

- 15:27 (2026-12-14): `run_inference.py` ran the frozen configs sequentially (log: results/logs/run_inference_*.log).
- Completed: baseline on cctv3 and square; improved on cctv3.
- **Stopped** (by the user) while improved was running on square: `results/improved/square/` holds only config.yaml and
  tracker.yaml. improved_reid was never run. The author decided not to run further experiments.
- Consequence: the frozen improved config has **no held-out (square) result**; all improved-vs-baseline numbers are on
  cctv3, the development video the config was tuned on (optimistic).
