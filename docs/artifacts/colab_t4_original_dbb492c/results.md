# Kết quả đo (tự sinh bởi `scripts/generate_report.py`, 2026-12-14T13:15:04+00:00)

### Đặc điểm cảnh (box YOLO26s 1280 px sau tracking)
| video | nguồn | người/frame (TB) | max | cao p10 (px) | cao median | cao p90 | tỉ lệ < 50 px | tỉ lệ bị che ≥ 30 % |
|---|---|---|---|---|---|---|---|---|
| cctv3 | improved/cctv3 | 12.7 | 17 | 89.0 | 162.5 | 304.0 | 0.005 | 0.363 |
| square | improved/square | 27.5 | 50 | 36.1 | 43.3 | 52.3 | 0.832 | 0.066 |

## Baseline, Improved, Improved+ReID (toàn bộ video, cấu hình đã đóng băng)
| cấu hình | video | số ID | ID/phút | ID switch ước tính/phút | độ dài track (s, median) | box/frame | FPS* | IDF1 | MOTA | IDSW | IDSW/phút | P | R | ID GT | ID dự đoán |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | cctv3 | 181 | 110.8 | – | 1.91 | 9.342 | 42.08 | 0.4733 | 0.5044 | 66 | 98.924 | 0.8535 | 0.6207 | 41 | 83 |
| baseline | square | 551 | 110.2 | – | 2.0 | 6.37 | 32.44 | 0.2204 | 0.1518 | 55 | 82.39 | 0.8088 | 0.2038 | 131 | 66 |
| improved | cctv3 | 87 | 53.26 | – | 7.41 | 12.696 | 21.41 | 0.8704 | 0.8422 | 12 | 17.986 | 0.923 | 0.9208 | 41 | 50 |
| improved | square | 700 | 140.0 | – | 6.28 | 27.529 | 13.49 | 0.9963 | 0.9925 | 12 | 17.976 | 0.9945 | 0.9989 | 131 | 132 |

### Nguyên nhân ID switch
![causes](assets/failure_causes.png)

| cấu hình | video | occlusion | small_target | weak_detection | long_gap | appearance_or_motion_change |
|---|---|---|---|---|---|---|
| baseline | cctv3 | 35 | 0 | 20 | 0 | 11 |
| baseline | square | 19 | 30 | 6 | 0 | 0 |
| improved | cctv3 | 8 | 0 | 2 | 0 | 2 |
| improved | square | 7 | 5 | 0 | 0 | 0 |

### Ảnh ID switch
![baseline_cctv3_00_occlusion_f48_id4to17](assets/failures/baseline_cctv3_00_occlusion_f48_id4to17.jpg)
![baseline_cctv3_01_weak_detection_f73_id32to10](assets/failures/baseline_cctv3_01_weak_detection_f73_id32to10.jpg)
![baseline_cctv3_02_occlusion_f122_id85to96](assets/failures/baseline_cctv3_02_occlusion_f122_id85to96.jpg)
![baseline_square_00_small_target_f10_id4to19](assets/failures/baseline_square_00_small_target_f10_id4to19.jpg)
![baseline_square_01_occlusion_f76_id134to5](assets/failures/baseline_square_01_occlusion_f76_id134to5.jpg)
![baseline_square_02_small_target_f126_id153to222](assets/failures/baseline_square_02_small_target_f126_id153to222.jpg)
![improved_cctv3_00_occlusion_f114_id8to19](assets/failures/improved_cctv3_00_occlusion_f114_id8to19.jpg)
![improved_cctv3_01_occlusion_f161_id19to32](assets/failures/improved_cctv3_01_occlusion_f161_id19to32.jpg)
![improved_cctv3_02_appearance_or_motion_change_f175_id32to35](assets/failures/improved_cctv3_02_appearance_or_motion_change_f175_id32to35.jpg)
![improved_square_00_small_target_f182_id69to18](assets/failures/improved_square_00_small_target_f182_id69to18.jpg)
![improved_square_01_occlusion_f183_id18to69](assets/failures/improved_square_01_occlusion_f183_id18to69.jpg)
![improved_square_02_occlusion_f191_id69to18](assets/failures/improved_square_02_occlusion_f191_id69to18.jpg)

## ReID (Rank-1 / mAP trên crop GT)
| video | model | Rank-1 | Rank-5 | mAP | crops | người |
|---|---|---|---|---|---|---|
| cctv3 | yolo26n-reid.onnx | 0.8499 | 0.9348 | 0.5365 | 982 | 41 |
| cctv3 | yolo26s-reid.onnx | 0.8437 | 0.9234 | 0.5277 | 982 | 41 |
| square | yolo26n-reid.onnx | 0.6473 | 0.8469 | 0.3339 | 1439 | 106 |
| square | yolo26s-reid.onnx | 0.5849 | 0.8062 | 0.2735 | 1439 | 106 |

## Hiệu năng
Máy đo: x86_64 – Intel(R) Xeon(R) CPU @ 2.00GHz (1 nhân), RAM 12.67 GB, GPU Tesla T4, Linux 6.6.159+ (Linux-6.6.159+-x86_64-with-glibc2.39), Python 3.13.18, torch 2.14.1+cu130, ultralytics 8.4.231, onnxruntime None. 500 frame/lần × 3 lần, bỏ 20 frame warm-up.

| cấu hình | video | FPS | ms/frame | YOLO ms | tracker+ReID ms | p95 ms | CPU % | GPU % | RAM MB | GPU mem (process) MB | GPU mem (toàn hệ thống) MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | cctv3 | 40.45 ± 0.5 | 24.01 ± 0.29 | 13.79 ± 0.14 | 3.52 ± 0.11 | 37.96 ± 3.01 | 117.0 ± 0.75 | 28.63 ± 3.12 | 1716.23 ± 6.86 | 67.3 ± 5.76 | 700.2 ± 8.0 |
| baseline | square | 32.09 ± 0.64 | 30.57 ± 0.63 | 15.89 ± 0.43 | 3.39 ± 0.08 | 55.47 ± 2.03 | 132.17 ± 2.69 | 24.0 ± 1.39 | 1753.93 ± 5.14 | 77.53 ± 7.27 | 714.87 ± 5.77 |
| improved | cctv3 | 21.63 ± 0.21 | 45.35 ± 0.46 | 17.89 ± 0.16 | 17.23 ± 0.21 | 61.48 ± 1.61 | 108.6 ± 0.92 | 38.03 ± 0.78 | 1773.63 ± 5.12 | 210.73 ± 35.6 | 850.2 ± 28.84 |
| improved | square | 13.11 ± 0.42 | 75.07 ± 2.46 | 26.05 ± 1.29 | 31.11 ± 0.78 | 101.05 ± 2.47 | 115.53 ± 1.37 | 34.63 ± 0.31 | 1796.97 ± 5.97 | 318.67 ± 36.6 | 960.2 ± 34.12 |

CPU % tính trên 1 nhân (100 % = 1 nhân). GPU % và GPU mem toàn hệ thống: `ioreg` (Apple) hoặc NVML (NVIDIA). GPU mem (process): bộ nhớ allocator của PyTorch (MPS driver / CUDA max allocated). Trên Apple Silicon, GPU dùng chung RAM với CPU.

*FPS trong bảng ablation / tuning chỉ để tham khảo (các thí nghiệm chạy song song); số đo hiệu năng chính thức là bảng Hiệu năng.*
