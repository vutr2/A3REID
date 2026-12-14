# Development trials (code checks, not reported results)

All on **cctv3 (development video)** only, made while writing the code on 2026-12-14:
- smoke_60_frames/ – first 60 frames, baseline config (pipeline smoke test).
- early_e0_e4_cctv3/ – e0 and e4 on cctv3, first runs of run_experiments.py (tracks identical to the later
  results/tuning/t0_reid_default run -> determinism check). Contains failure images from an early version of the
  crop code (crop region was later changed to the union of both boxes).
- compare_detectors_smoke/ – 5 frames, code check of compare_detectors.py.
- benchmark_smoke/ – 40 frames x 2 repeats, code check of run_benchmark.py (ran in parallel with other jobs, not valid as a benchmark).
