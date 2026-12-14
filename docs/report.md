# A3 – Improving Re-ID performance (target: people)

Code and how to re-run: [README](../README.md) · References [R*, P*, H*]: [references.md](references.md) · Raw metrics: [artifacts/colab_t4/](artifacts/colab_t4/) · AI usage log: [ai_usage_log.md](ai_usage_log.md)

## 1. Assignment and data

**A3:** detect people, track them, and keep each person's ID through occlusion and when they leave and re-enter the frame. Approach: measure, improve on the development (dev) video only, freeze the configuration, then evaluate on the test video.

| | cctv3 (dev) | square (test) |
|---|---|---|
| Scene; video | Crowded shop, high-angle camera; 1270×720, 13.1 fps, 98 s | Distant public square; 1920×1080, 15.0 fps, 300 s |
| Ground truth (checked by hand in CVAT) | 40 s, 6,767 boxes, 41 people, median height 156 px | 40 s, 14,468 boxes, 131 people, median height 42 px |
| Main difficulty | Occlusion by shelves and other people | Very small people walking close together |

square has 15 H.264 decoding errors (4 inside the annotated segment); every frame still decodes. The two videos share no people, so Re-ID is evaluated **within a single camera** only.

## 2. Model selection

- **Detector:** YOLO11n, YOLO26n, YOLO26s (COCO-trained). Chosen: **YOLO26s at 1280 px**, with mAP 48.6 vs 40.9 for YOLO26n at a T4 latency of 2.5 vs 1.7 ms [R1]. A large input is needed because people in square are about 40 px tall.
- **Tracker:** ByteTrack [P1], BoT-SORT [P2], BoT-SORT + ReID (YOLO26s-reid [R3]). Tuned on cctv3 only, with a proxy metric because GT did not exist yet (details in Appendix B). Raising `new_track_thresh` was the most effective change. ReID with default parameters made results *worse*, and even after tuning it only matched the non-ReID tracker while running about 7× slower.
- **Final (frozen) configuration:** YOLO26s 1280 + BoT-SORT **without ReID**, `track_buffer` 90, `new_track_thresh` 0.5. **Baseline:** YOLO26n 640 + ByteTrack with default parameters.

## 3. Measurement method

- **Matching and metrics:** a box is correct if IoU ≥ 0.5 with a GT box, matched one-to-one (Hungarian). MOTA / IDSW / Frag follow CLEAR MOT [P6], IDF1 follows [P5]. IDSW/min is computed over the annotated segment. P / R are measured on the tracker output (detector confidence ≥ 0.1). Rank-1 / mAP use GT crops [P9]. All metrics agree with py-motmetrics [T2] on the real GT. GT rules are in Appendix A.
- **Machine:** Google Colab, Tesla T4 (driver 580.82.07, CUDA 13.0), Intel Xeon 2.0 GHz (1 core / 2 threads), 12.7 GB RAM, Linux 6.6 (glibc 2.39), Python 3.13.18, torch 2.14.1+cu130, ultralytics 8.4.231.
- **Performance:** sequential runs of 500 frames, 20 warm-up frames excluded, 3 repetitions (mean ± std); FPS is end to end, including decoding.
- **Reproducibility:** sha256 of videos / models / GT, pinned libraries, `seed = 0`; re-evaluating the saved tracks reproduces every metric.

## 4. Results

| | Video | IDF1 | MOTA | IDSW (/min) | Frag | P | R | FPS (T4) |
|---|---|---|---|---|---|---|---|---|
| Baseline | cctv3 | 0.473 | 0.504 | 67 (100.4) | 99 | 0.854 | 0.621 | 40.5 ± 0.5 |
| **Improved** | cctv3 | **0.870** | **0.842** | **12 (18.0)** | **31** | 0.923 | 0.921 | 21.6 ± 0.2 |
| Baseline | square | 0.220 | 0.152 | 55 (82.4) | 235 | 0.809 | 0.204 | 32.1 ± 0.6 |
| Improved ⚠ | square | 0.996 | 0.993 | 12 (18.0) | 15 | 0.995 | 0.999 | 13.1 ± 0.4 |

- ⚠ **Not an independent result.** The GT was corrected from pre-annotations produced by the improved configuration, and 99.8 % of square's GT boxes were left unchanged. This score mainly reflects how little was edited (section 5, Appendix A).
- **What is reliable:**
  - Baseline misses about 80 % of person boxes on square (R = 0.20).
  - On cctv3, improved cuts ID switches by 82 % and whole-video IDs from 181 to 87. This is in-sample, since cctv3 was the tuning video.
- **ReID:** Rank-1 / mAP on GT crops is 0.85 / 0.54 on cctv3 but only 0.65 / 0.33 on square. The larger ReID model was not better (Appendix B).
- **Speed:** the GPU is only 24–38 % busy. On this 1-core VM the tracker's camera motion compensation (17–31 ms per frame on the CPU) is the bottleneck.
- **12th-gen i9 + RTX 3080 Ti (estimated, not measured):** about 4.2× the FP32 compute of a T4 [H1, H2]. Even with CPU steps unchanged, this gives a lower bound of about 31 FPS on cctv3 and 18 FPS on square (Appendix B).

**Failure analysis.** Occlusion is the main cause of ID switches on cctv3 (36 of 67 for baseline, 8 of 12 for improved). Small size is the main cause on square (30 of 55 for baseline). All 12 ID switches of improved on square come from **one pair of people** walking side by side whose IDs keep swapping.

Figures 1–2 (Appendix C) show both cases: an occlusion in the shop and the swapping pair on square.

## 5. Limitations

1. **GT bias:** the size of the improvement on the test video cannot be stated until there is an independent annotation.
2. **Proxy-based selection:** the configuration was chosen before GT existed, and the proxy metric cannot see two people swapping IDs.
3. **Within-camera Re-ID only:** same-camera, time-adjacent crops are easier than real multi-camera Re-ID.
4. **Performance:** measured on a 1-core CPU VM without TensorRT. The ReID variant was not benchmarked or evaluated on the test video.
5. **Short GT:** 40 s per video and one annotator.

## 6. Improvement plan

| Method | Cost / time | Expected effect |
|---|---|---|
| Re-annotate square independently (no improved pre-annotations, second reviewer) | 1–2 person-days | A trustworthy test result |
| Use ReID to re-attach lost tracks, plus offline tracklet linking / interpolation (AFLink, GSI [P4]); tune against IDF1 on dev GT | Medium, 2–3 days | Targets occlusion, the largest error group |
| TensorRT FP16; move camera motion compensation to the GPU or disable it (the cameras are fixed) | Low | Removes the 17–31 ms CPU bottleneck, close to real time |

More options (ReID fine-tuning, tiling for small people) are listed in Appendix B.

---

## Appendix A – Ground truth and evaluation criteria

### Annotation process

1. Create pre-annotations: `python scripts/generate_annotations.py --video <video> --start <f0> --end <f1>`. The script outputs `images.zip`, `preannotations_mot.zip` (CVAT MOT 1.1) and `segment.json`.
2. In CVAT: create a task with the label `person`, load the pre-annotations, correct every box and every ID, and export as MOT 1.1.
3. Convert and check: `scripts/prepare_ground_truth.py --video <video> --export <zip> --annotator "<name>"`, then `scripts/validate_annotations.py`. The checks cover frame range, duplicate (frame, ID) pairs, boxes inside the image, and the sha256 in `manifest.json`. Both videos pass; 9 boxes on square are less than 10 px tall.

### Annotation rules

- Annotate every person with at least about 1/4 of the body visible. Do not annotate people in pictures, posters or reflections.
- The box tightly covers the visible part of the body.
- One ID per person for the whole segment. Keep the same ID through occlusion and when the person leaves and re-enters the frame, if they can be recognised.
- Draw no box while the person is fully occluded.
- Mark uncertain boxes as `ignored`; they are skipped when scoring.

### Metric criteria

- **Matching:** IoU ≥ 0.5, Hungarian algorithm; a pair with IoU < 0.5 is never matched. CLEAR MOT keeps the previous frame's pair if its IoU is still ≥ 0.5.
- **IDF1:** one GT ID ↔ predicted ID assignment for the whole segment, maximising the number of overlapping frames [P5].
- **P / R:** on the tracker output, detector confidence ≥ 0.1, tracker parameters from the frozen config.
- **Rank-1 / mAP:** cosine similarity; one GT crop at least 40 px tall every 0.5 s; gallery items of the same person in the same 2 s window as the query are excluded.

### GT bias (`scripts/annotation_bias.py`)

| | cctv3 | square |
|---|---|---|
| GT boxes unchanged from pre-annotation (IoU ≥ 0.99) | 84.4 % | 99.8 % |
| Number of IDs: pre-annotation → GT | 50 → 41 | 132 → 131 |
| Improved output vs pre-annotation on the GT segment | identical (IDF1 = 1.0) | identical (IDF1 = 1.0) |

## Appendix B – Additional results

### Tracker tuning on cctv3 (proxy: probable ID switches per minute, before GT existed)

| Step | Proxy / min |
|---|---|
| Baseline (YOLO26n 640 + ByteTrack) | 75.3 |
| + YOLO26s, + 1280 px input | 75.9 → 64.3 |
| + BoT-SORT (camera motion compensation) | 50.8 |
| + ReID, default parameters | 76.5 (worse: appearance is only used when IoU ≥ 0.5) |
| + ReID, `proximity_thresh` 0.2, `track_buffer` 90 | 65.5 → 58.8 |
| + `new_track_thresh` 0.5 (ReID) | 17.7 |
| Same parameters without ReID (BoT-SORT, chosen) | 18.4, about 7× faster |

### Whole-video ID counts

| | cctv3 | square |
|---|---|---|
| Baseline | 181 IDs, median track 1.9 s | 551 IDs, 6.4 boxes/frame |
| Improved | 87 IDs, median track 7.4 s | 700 IDs, 27.5 boxes/frame (about 4× more people detected) |

### ReID (Rank-1 / mAP on GT crops)

| Model | cctv3 | square |
|---|---|---|
| YOLO26n-reid | 0.850 / 0.537 | 0.647 / 0.334 |
| YOLO26s-reid | 0.844 / 0.528 | 0.585 / 0.274 |

### ID-switch causes (GT, rule-based)

| | Occlusion | Small person | Weak box | Other |
|---|---|---|---|---|
| Baseline cctv3 (67) | 36 | 0 | 20 | 11 |
| Improved cctv3 (12) | 8 | 0 | 2 | 2 |
| Baseline square (55) | 19 | 30 | 6 | 0 |
| Improved square (12) | 7 | 5 | 0 | 0 |

### Performance on Colab T4 (per frame)

| | Video | ms/frame | YOLO ms | Tracker ms | GPU % | CPU % | RAM |
|---|---|---|---|---|---|---|---|
| Baseline | cctv3 | 24.0 | 13.8 | 3.5 | 29 | 117 | 1.7 GB |
| Baseline | square | 30.6 | 15.9 | 3.4 | 24 | 132 | 1.8 GB |
| Improved | cctv3 | 45.4 | 17.9 | 17.2 | 38 | 109 | 1.8 GB |
| Improved | square | 75.1 | 26.1 | 31.1 | 35 | 116 | 1.8 GB |

**RTX 3080 Ti estimate.**
- The 3080 Ti delivers about 34 TFLOPS FP32 (10,240 cores × 1.67 GHz [H1]), vs 8.1 TFLOPS for the T4 [H2], a ratio of about 4.2×.
- Dividing only the YOLO time by 4.2 and keeping every CPU step at its T4 timing gives 31.7 ms/frame on cctv3 (≈ 31 FPS) and 55.2 ms/frame on square (≈ 18 FPS).
- This is a lower bound: a desktop CPU would shorten the tracker step and TensorRT was not used, but neither was measured.

### Other improvement options

- **Fine-tune ReID on crops from the same cameras.** Cost: high, several days plus a GPU. Expected effect: better separation of people walking side by side.
- **Tiling or higher resolution for small people on square.** Cost: medium. Expected effect: fewer small-person errors.

## Appendix C – ID-switch examples

Generated by `scripts/make_failure_figures.py`. Left: last frame of the old ID; right: first frame of the new ID, with the same crop region. The two IDs involved have thick borders. The heads of all people are blurred for privacy.

![Figure 1 – cctv3, improved: ID 8 becomes ID 19 after 47 frames behind other people (occlusion)](assets/id_switch/cctv3_occlusion_id8_to_19.png)

**Figure 1.** cctv3, improved configuration. A shopper (GT person 10) is hidden behind other people for 47 frames and comes back with a new ID (8 → 19).

![Figure 2 – square, improved: IDs 18 and 69 swap between two people walking side by side](assets/id_switch/square_pair_swap_id18_to_69.png)

**Figure 2.** square, improved configuration. Two people about 50 px tall walk side by side and their boxes overlap. ID 18 passes to ID 69 in one frame. This pair causes all 12 ID switches of improved on square.

## Appendix D – Verification notes

- **Metric fix:** cross-checking against py-motmetrics showed the Hungarian step could pick a pair with IoU < 0.5. After the fix, baseline / cctv3 went from 66 to 67 IDSW and MOTA from 0.5044 to 0.5042; nothing else changed. The originals are kept in `artifacts/colab_t4_original_dbb492c/`.
- **Development-stage evidence** (Mac M5): `artifacts/experiments/`, `artifacts/tuning/SELECTION.md`, `artifacts/experiments/INTEGRITY_NOTE.md`. Ablation runs e0–e3 were run on square before the dev / test rule existed and were not used to choose any parameter.
