# Nguồn trích dẫn

Tất cả URL được truy cập và kiểm tra (HTTP 200) ngày **2026-12-14**. Số liệu lấy từ nguồn được ghi rõ ở cột "Dùng cho".

## Mô hình và thư viện

| # | Nguồn | URL | Dùng cho |
|---|---|---|---|
| R1 | Ultralytics YOLO26 – docs | https://docs.ultralytics.com/models/yolo26/ | YOLO26n/s: mAP COCO 40.9 / 48.6, latency T4 TensorRT10 1.7 / 2.5 ms, params 2.4 / 9.5 M, FLOPs 5.5 / 20.9 B (bảng "Performance", input 640) |
| R2 | Ultralytics YOLO11 – docs | https://docs.ultralytics.com/models/yolo11/ | YOLO11n: mAP 39.5, T4 TensorRT10 1.5 ms (ứng viên so sánh) |
| R3 | Ultralytics – Multi-object tracking (mode=track) | https://docs.ultralytics.com/modes/track/ | Danh sách tracker, ý nghĩa tham số (`track_buffer`, `match_thresh`, `with_reid`…), bảng ReID encoder YOLO26-reid (448 px; n: 2.8 M / 2.0 B FLOPs; s: 7.5 M / 6.6 B FLOPs) |
| R4 | Ultralytics assets release v8.4.0 | https://github.com/ultralytics/assets/releases/tag/v8.4.0 | File trọng số `yolo11n/s.pt`, `yolo26n/s.pt`, `yolo26n/s-reid.onnx` (sha256 trong `models/manifest.json`) |
| R5 | Ultralytics source + license (AGPL-3.0) | https://github.com/ultralytics/ultralytics , https://github.com/ultralytics/ultralytics/blob/main/LICENSE | Cài đặt ByteTrack / BoT-SORT dùng trong bài (ultralytics 8.4.231) |
| R6 | ONNX Runtime | https://onnxruntime.ai/ | Chạy ReID encoder `.onnx` |
| R7 | PyTorch MPS backend | https://pytorch.org/docs/stable/notes/mps.html | Chạy YOLO trên GPU Apple (Metal) |
| R8 | SciPy `linear_sum_assignment` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html | Hungarian matching trong đánh giá (MOTA, IDF1, P/R) |
| R9 | CVAT – MOT format | https://docs.cvat.ai/docs/dataset_management/formats/format-mot/ | Định dạng nhập / xuất nhãn (`gt/gt.txt`, `gt/labels.txt`) |

## Bài báo (phương pháp và chỉ số)

| # | Nguồn | URL | Dùng cho |
|---|---|---|---|
| P1 | Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022 | https://arxiv.org/abs/2110.06864 | Tracker baseline (ghép 2 tầng box điểm cao / thấp) |
| P2 | Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022 | https://arxiv.org/abs/2206.14651 | Tracker cải tiến (camera motion compensation + ReID) |
| P3 | Wojke et al., *Simple Online and Realtime Tracking with a Deep Association Metric* (DeepSORT), 2017 | https://arxiv.org/abs/1703.07402 | Ý tưởng kết hợp appearance + motion |
| P4 | Du et al., *StrongSORT: Make DeepSORT Great Again*, 2022 | https://arxiv.org/abs/2202.13514 | Hướng cải thiện (EMA appearance, AFLink, GSI) |
| P5 | Ristani et al., *Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking*, ECCVW 2016 | https://arxiv.org/abs/1609.01775 | Định nghĩa IDF1 / IDP / IDR |
| P6 | Bernardin & Stiefelhagen, *Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics*, 2008 | https://link.springer.com/article/10.1155/2008/246309 | Định nghĩa MOTA, MOTP, ID switch, fragmentation |
| P7 | Milan et al., *MOT16: A Benchmark for Multi-Object Tracking*, 2016 | https://arxiv.org/abs/1603.00831 | Định dạng MOT, quy ước MT / ML, IoU 0.5 |
| P8 | Luiten et al., *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking*, IJCV 2020 | https://arxiv.org/abs/2009.07736 | Hạn chế của MOTA / IDF1 (thảo luận) |
| P9 | Zheng et al., *Scalable Person Re-identification: A Benchmark* (Market-1501), ICCV 2015 | https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Zheng_Scalable_Person_Re-Identification_ICCV_2015_paper.html | Giao thức Rank-1 / mAP |
| P10 | Lin et al., *Microsoft COCO: Common Objects in Context*, 2014 | https://arxiv.org/abs/1405.0312 , https://cocodataset.org/ | Dữ liệu huấn luyện của detector (lớp `person` = 0) |

## Công cụ đánh giá tham khảo (không dùng trực tiếp)

| # | Nguồn | URL | Ghi chú |
|---|---|---|---|
| T1 | TrackEval (HOTA / CLEAR / Identity) | https://github.com/JonathonLuiten/TrackEval | Cài đặt chuẩn để đối chiếu `src/evaluation.py` |
| T2 | py-motmetrics | https://github.com/cheind/py-motmetrics | Như trên |

## Phần cứng (căn cứ ước tính hiệu năng)

| # | Nguồn | URL | Dùng cho |
|---|---|---|---|
| H1 | NVIDIA GeForce RTX 3080 / 3080 Ti – thông số | https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/ | 3080 Ti: 10240 CUDA cores, boost 1.67 GHz, 12 GB GDDR6X |
| H2 | NVIDIA T4 – thông số | https://www.nvidia.com/en-us/data-center/tesla-t4/ | T4: 2560 CUDA cores, 8.1 TFLOPS FP32, 65 TFLOPS FP16 (GPU dùng trong bảng latency của R1, R2) |
| H3 | Apple MacBook Pro – thông số | https://www.apple.com/macbook-pro/specs/ | Máy đo: MacBook Pro M5 (Mac17,2) |

Ghi chú: trang thông số Intel ARK của i9-12900K chặn truy cập tự động (HTTP 403) nên không trích số liệu từ đó; phần ước tính cho i9 thế hệ 12 chỉ dựa trên phép đo thời gian các bước chạy CPU trong bài (xem báo cáo).

## Dữ liệu

| # | Nguồn | Ghi chú |
|---|---|---|
| D1 | `cctv3.mp4`, `square.mp4` | Video do bài tập cung cấp (không công khai, không commit). sha256 trong `configs/dataset.yaml` để kiểm tra đúng file. |
