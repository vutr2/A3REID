# A3 – Cải thiện hiệu suất Re-ID (người)

Pipeline phát hiện người, tracking và Re-ID cho video CCTV: **YOLO26** (detection) + **ByteTrack / BoT-SORT** (tracking) + **YOLO26-reid** (appearance embedding). Pipeline đo số ID, ID switch mỗi phút, IDF1 / MOTA / Precision / Recall / Rank-1 / mAP (khi có ground truth), FPS, GPU và bộ nhớ, đồng thời trích ảnh các trường hợp ID switch.

- Báo cáo: [docs/report.md](docs/report.md)
- Bảng số liệu tự sinh: [docs/results.md](docs/results.md)
- Nguồn trích dẫn: [docs/references.md](docs/references.md)
- Hướng dẫn gán nhãn GT: [docs/annotation_guide.md](docs/annotation_guide.md)
- Notebook chạy lại toàn bộ: [notebooks/reproduction.ipynb](notebooks/reproduction.ipynb)

## Cấu trúc

```
configs/            dataset.yaml, baseline.yaml, improved.yaml, experiments.yaml (ablation), tuning.yaml, trackers/*.yaml
src/                video, schemas, detector, tracker, pipeline, profiler, evaluation, association, mot_io, reid,
                    failure_analysis, visualization, config, utils
scripts/            từng bước của quy trình (xem dưới)
tests/              pytest (không cần GPU / video thật)
data/videos/        video đầu vào (không commit)
data/annotations/   ground truth  <split>/<video>/gt.txt + manifest.json
models/             trọng số (không commit, sha256 trong models/manifest.json)
results/            kết quả chạy (không commit)
docs/               báo cáo, bảng kết quả, hình
```

## Cài đặt

Đã kiểm tra trên macOS 27.2.1 (Apple M5, MPS) với Python 3.14.4. Trên máy NVIDIA, cài bản `torch` có CUDA; code tự chọn `cuda:0`, rồi `mps`, rồi `cpu`.

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt     # đúng phiên bản đã dùng
python scripts/download_models.py        # YOLO11/26 + YOLO26-reid từ Ultralytics release v8.4.0, ghi sha256
```

**Google Colab (GPU):** dùng `pip install -r requirements-colab.txt` (giữ torch có sẵn của Colab, khóa `ultralytics==8.4.231`), hoặc mở [notebooks/colab_preannotation.ipynb](notebooks/colab_preannotation.ipynb).

Đặt `cctv3.mp4` và `square.mp4` vào `data/videos/`. `configs/dataset.yaml` có sha256 của hai file này để kiểm tra đúng dữ liệu.

## Chạy lại toàn bộ

```bash
python scripts/analyze_data.py                         # metadata, sha256, contact sheet -> results/dataset_analysis
python scripts/compare_detectors.py                    # 4 ứng viên detector -> results/detector_comparison
python scripts/run_experiments.py                      # ablation e0..e5 trên 2 video -> results/experiments
python scripts/run_experiments.py --experiments configs/tuning.yaml --videos cctv3 --output-dir results/tuning
python scripts/run_inference.py --config configs/baseline.yaml
python scripts/run_inference.py --config configs/improved.yaml
python scripts/run_evaluation.py                       # GT metrics (nếu có) + ảnh ID switch -> */failures/
python scripts/run_benchmark.py                        # FPS / latency / CPU / GPU / RAM, 3 lần lặp -> results/benchmarks
python scripts/generate_report.py                      # docs/results.md + docs/assets/
pytest -q
```

Tính tái lập: phiên bản thư viện được khóa trong `requirements-lock.txt`, trọng số được kiểm tra bằng sha256, video cũng được kiểm tra bằng sha256, và `seed = 0`. Mỗi lần chạy ghi `config.yaml`, `tracker.yaml` và `run.json` (cấu hình, sha256 video / model, thông tin máy, thời gian từng bước) cạnh `tracks.txt` (định dạng MOTChallenge). Kết quả tracking xác định (deterministic) trên cùng máy và cùng phiên bản thư viện. FPS thay đổi theo tải máy, nên benchmark báo mean ± std của 3 lần chạy.

## Ground truth

Các chỉ số IDF1, MOTA, ID switch thật, Precision / Recall và Rank-1 / mAP cần nhãn do người kiểm tra. Quy trình gồm: pre-annotation, sửa trên CVAT, rồi `prepare_ground_truth.py` và `validate_annotations.py`. Chi tiết trong [docs/annotation_guide.md](docs/annotation_guide.md). Khi đã có `data/annotations/...`, chạy lại `run_experiments.py`, `run_evaluation.py` và `generate_report.py` để điền các cột GT.
