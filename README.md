# A3 – Improving Re-ID performance (people)

Person detection, tracking and Re-ID pipeline for CCTV video: **YOLO26** (detection) + **ByteTrack / BoT-SORT** (tracking) + **YOLO26-reid** (appearance embedding). It measures the number of IDs, ID switches per minute, IDF1 / MOTA / fragmentation / precision / recall against ground truth, Rank-1 / mAP, FPS, GPU and RAM usage, and extracts images of ID-switch cases.

| Document | |
|---|---|
| Report | [docs/report.md](docs/report.md) |
| Results of the official run (Colab T4) | [docs/results_colab_t4.md](docs/results_colab_t4.md) |
| Original / development / audit evidence | [docs/artifacts/](docs/artifacts/) (see "Evidence" below) |
| References | [docs/references.md](docs/references.md) |
| AI usage log, AI retrospective | [docs/ai_usage_log.md](docs/ai_usage_log.md), [docs/ai_retrospective.md](docs/ai_retrospective.md) |

## Structure

```
configs/          dataset.yaml (video sha256), baseline.yaml, improved.yaml (frozen), improved_reid.yaml,
                  experiments.yaml (ablation), tuning.yaml (tuning on cctv3), trackers/*.yaml
src/              video, schemas, detector, tracker, pipeline, profiler, evaluation, association, mot_io, reid,
                  failure_analysis, visualization, config, utils
scripts/          one script per step of the workflow (see below)
tests/            pytest (no GPU or real video needed)
notebooks/        colab_reproduction.ipynb (full re-run), colab_preannotation.ipynb, reproduction.ipynb
reproducibility/  commit, pip freeze, nvidia-smi and machine info of the official run + reference_metrics.json
data/             videos, ground truth, pre-annotations    (NOT committed – private CCTV data)
models/           weights (NOT committed; sha256 in models/manifest.json)
results/          run outputs, tracks, person crops (NOT committed)
docs/             documents, result tables, summary figures, artifacts (JSON / YAML, no images of people)
```

## Environments

| Environment | File | Tested |
|---|---|---|
| **Linux + CUDA 13.0** (official run: Colab, Tesla T4, driver 580.82.07, Python 3.13.18, torch 2.14.1+cu130) | `requirements-linux-cuda.txt` | Versions taken from `reproducibility/requirements-colab-freeze.txt`. Installing from this file on a fresh runtime has **not been tested yet**. |
| macOS Apple Silicon (MPS), Python 3.14.4 | `requirements-lock.txt` | Yes (development) |
| Colab, keeping its preinstalled torch | `requirements-colab.txt` | Yes (pre-annotation) |

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-linux-cuda.txt   # or requirements-lock.txt on a Mac
python scripts/download_models.py            # Ultralytics v8.4.0 weights, sha256 checked against models/manifest.json
```

## Data (not in the repository)

```
data/videos/cctv3.mp4, data/videos/square.mp4                     # sha256 in configs/dataset.yaml
data/annotations/development/cctv3/{gt.txt, manifest.json}        # GT frames 0–523
data/annotations/test/square/{gt.txt, manifest.json}              # GT frames 0–599
```

```bash
python scripts/verify_inputs.py --require-gt   # sha256 of videos, GT (from its manifest) and models
python scripts/validate_annotations.py         # GT format, frame range, duplicate (frame, id) checks
```

## Reproducing the official results

**Colab:** open [notebooks/colab_reproduction.ipynb](notebooks/colab_reproduction.ipynb), edit the configuration cell (Drive paths), then *Run all*.

**Command line** (same steps as the notebook):

```bash
pytest -q
python scripts/run_inference.py --config configs/baseline.yaml
python scripts/run_inference.py --config configs/improved.yaml
python scripts/run_evaluation.py --runs-dirs results/baseline results/improved   # GT metrics, failure causes, Rank-1/mAP
python scripts/crosscheck_metrics.py                                             # cross-check against py-motmetrics
python scripts/run_benchmark.py --configs configs/baseline.yaml configs/improved.yaml --num-frames 500 --repeats 3
python scripts/check_reproduction.py                                             # compare with reproducibility/reference_metrics.json
python scripts/generate_report.py --tag <run_name>                               # docs/results_<tag>.md, docs/artifacts/<tag>/
```

- `check_reproduction.py` exits with a non-zero code when a strict check fails. Strict checks: video / model sha256, frame counts, and, on the same GPU type, `tracks.txt`, ID counts and every GT metric. Rank-1 / mAP (±0.01) and FPS (±25 %) are informative only. Known corrections from the audit are listed separately.
- No script deletes earlier results: a file whose content changed is moved to `history/<timestamp>/` before the new one is written. `reference_metrics.json` is never overwritten.

**Development stage** (run on a Mac M5, results in `docs/artifacts/{experiments,tuning,dev_trials}`; *not* needed to reproduce the official results):

```bash
python scripts/analyze_data.py
python scripts/run_experiments.py                                                # ablation e0..e5
python scripts/run_experiments.py --experiments configs/tuning.yaml --videos cctv3 --output-dir results/tuning
```

## Evidence

| Folder | Content |
|---|---|
| `docs/artifacts/` (top level) | Development stage on a Mac M5: ablation, tuning, configuration selection rule (`tuning/SELECTION.md`), integrity note (`experiments/INTEGRITY_NOTE.md`) |
| `docs/artifacts/colab_t4_original_dbb492c/` | Untouched copy of the official run's outputs (Colab T4, commit `dbb492c`) |
| `docs/artifacts/colab_t4/` | The same run after the audit: re-evaluated with the fixed code, with the motmetrics cross-check, the reproduction check, and `history/` holding the originals |
| `reproducibility/` | Colab environment (commit, pip freeze, nvidia-smi, `system_info.json`) and `reference_metrics.json` |

## Privacy

Videos, ground truth, pre-annotations, `tracks.txt`, person crops and demo videos are **never committed** (`.gitignore`). Only aggregate metrics (JSON / YAML / CSV) and charts are committed.
