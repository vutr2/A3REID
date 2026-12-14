# References

Every URL was opened and checked (HTTP 200) on **2026-12-14**. The "Used for" column states which figures were taken from each source.

## Models and libraries

| # | Source | URL | Used for |
|---|---|---|---|
| R1 | Ultralytics YOLO26 – docs | https://docs.ultralytics.com/models/yolo26/ | YOLO26n/s: COCO mAP 40.9 / 48.6, T4 TensorRT10 latency 1.7 / 2.5 ms, params 2.4 / 9.5 M, FLOPs 5.5 / 20.9 B ("Performance" table, 640 input) |
| R2 | Ultralytics YOLO11 – docs | https://docs.ultralytics.com/models/yolo11/ | YOLO11n: mAP 39.5, T4 TensorRT10 1.5 ms (candidate for comparison) |
| R3 | Ultralytics – Multi-object tracking (mode=track) | https://docs.ultralytics.com/modes/track/ | List of trackers, meaning of parameters (`track_buffer`, `match_thresh`, `with_reid`…), YOLO26-reid ReID encoder table (448 px; n: 2.8 M / 2.0 B FLOPs; s: 7.5 M / 6.6 B FLOPs) |
| R4 | Ultralytics assets release v8.4.0 | https://github.com/ultralytics/assets/releases/tag/v8.4.0 | Weight files `yolo11n/s.pt`, `yolo26n/s.pt`, `yolo26n/s-reid.onnx` (sha256 in `models/manifest.json`) |
| R5 | Ultralytics source + license (AGPL-3.0) | https://github.com/ultralytics/ultralytics , https://github.com/ultralytics/ultralytics/blob/main/LICENSE | ByteTrack / BoT-SORT implementations used in this work (ultralytics 8.4.231) |
| R6 | ONNX Runtime | https://onnxruntime.ai/ | Running the `.onnx` ReID encoder |
| R7 | PyTorch MPS backend | https://pytorch.org/docs/stable/notes/mps.html | Running YOLO on the Apple GPU (Metal) during development |
| R8 | SciPy `linear_sum_assignment` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html | Hungarian matching in the evaluation (MOTA, IDF1, P/R) |
| R9 | CVAT – MOT format | https://docs.cvat.ai/docs/dataset_management/formats/format-mot/ | Label import / export format (`gt/gt.txt`, `gt/labels.txt`) |

## Papers (methods and metrics)

| # | Source | URL | Used for |
|---|---|---|---|
| P1 | Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022 | https://arxiv.org/abs/2110.06864 | Baseline tracker (two-stage matching of high / low score boxes) |
| P2 | Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022 | https://arxiv.org/abs/2206.14651 | Improved tracker (camera motion compensation + ReID) |
| P3 | Wojke et al., *Simple Online and Realtime Tracking with a Deep Association Metric* (DeepSORT), 2017 | https://arxiv.org/abs/1703.07402 | Combining appearance and motion |
| P4 | Du et al., *StrongSORT: Make DeepSORT Great Again*, 2022 | https://arxiv.org/abs/2202.13514 | Improvement directions (EMA appearance, AFLink, GSI) |
| P5 | Ristani et al., *Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking*, ECCVW 2016 | https://arxiv.org/abs/1609.01775 | Definition of IDF1 / IDP / IDR |
| P6 | Bernardin & Stiefelhagen, *Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics*, 2008 | https://link.springer.com/article/10.1155/2008/246309 | Definition of MOTA, MOTP, ID switch, fragmentation |
| P7 | Milan et al., *MOT16: A Benchmark for Multi-Object Tracking*, 2016 | https://arxiv.org/abs/1603.00831 | MOT format, MT / ML conventions, IoU 0.5 |
| P8 | Luiten et al., *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking*, IJCV 2020 | https://arxiv.org/abs/2009.07736 | Limitations of MOTA / IDF1 (discussion) |
| P9 | Zheng et al., *Scalable Person Re-identification: A Benchmark* (Market-1501), ICCV 2015 | https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Zheng_Scalable_Person_Re-Identification_ICCV_2015_paper.html | Rank-1 / mAP protocol |
| P10 | Lin et al., *Microsoft COCO: Common Objects in Context*, 2014 | https://arxiv.org/abs/1405.0312 , https://cocodataset.org/ | Detector training data (class `person` = 0) |

## Reference evaluation tools

| # | Source | URL | Note |
|---|---|---|---|
| T1 | TrackEval (HOTA / CLEAR / Identity) | https://github.com/JonathonLuiten/TrackEval | Not used: it was not installed in this environment (installing it from GitHub was not possible here) |
| T2 | py-motmetrics 1.4.0 | https://github.com/cheind/py-motmetrics | Used to cross-check every tracking metric of `src/evaluation.py` on the real ground truth (`scripts/crosscheck_metrics.py`, `tests/test_evaluation_vs_motmetrics.py`) |

## Hardware (basis for the performance estimate)

| # | Source | URL | Used for |
|---|---|---|---|
| H1 | NVIDIA GeForce RTX 3080 / 3080 Ti – specifications | https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/ | 3080 Ti: 10,240 CUDA cores, 1.67 GHz boost, 12 GB GDDR6X |
| H2 | NVIDIA T4 – specifications | https://www.nvidia.com/en-us/data-center/tesla-t4/ | T4: 2,560 CUDA cores, 8.1 TFLOPS FP32, 65 TFLOPS FP16 (the GPU of the official measurements and of the latency tables in R1, R2) |
| H3 | Apple MacBook Pro – specifications | https://www.apple.com/macbook-pro/specs/ | Development machine: MacBook Pro M5 (Mac17,2) |

Note: the Intel ARK page for the i9-12900K blocks automated access (HTTP 403), so no figure was taken from it. The 12th-gen i9 + RTX 3080 Ti estimate keeps the CPU-step timings measured on the T4 machine unchanged (see the report).

## Data

| # | Source | Note |
|---|---|---|
| D1 | `cctv3.mp4`, `square.mp4` | Videos provided with the assignment (private, not committed). sha256 in `configs/dataset.yaml` to check the files are the right ones. |
