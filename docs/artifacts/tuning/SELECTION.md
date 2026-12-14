# Model / parameter selection and freeze

Selection used **cctv3 (development video) only**. No result on square (held-out test video) was used.
Early square runs (ablation e0-e3, before this rule existed) are documented in results/experiments/INTEGRITY_NOTE.md.

## Data used (cctv3, 1283 frames, 0.98 min, no ground truth)

"probable switches" = a new ID that starts within 5 s and within one box height of where another ID ended, with
similar box size (src/failure_analysis.py::find_probable_id_switches). It measures fragmentation; it can NOT see
identity swaps between two people (needs ground truth). FPS* = indicative only (jobs ran in parallel).

| run | IDs | boxes/frame | median track (s) | probable switches | per min | FPS* |
|---|---|---|---|---|---|---|
| e0_baseline (YOLO26n 640 + ByteTrack) | 187 | 9.33 | 1.76 | 123 | 75.3 | 96.4 |
| e1_detector_s (YOLO26s 640) | 211 | 12.56 | 2.22 | 124 | 75.9 | 67.5 |
| e2_imgsz_1280 | 196 | 13.62 | 2.67 | 105 | 64.3 | 29.3 |
| e3_botsort (GMC, no ReID) | 174 | 13.72 | 3.21 | 83 | 50.8 | 26.8 |
| e4 / t0 BoT-SORT + ReID defaults | 226 | 14.00 | 2.29 | 125 | 76.5 | 2.7-5.6 |
| t1 + proximity 0.2 | 208 | 14.01 | 2.22 | 107 | 65.5 | 2.9 |
| t2 + track_buffer 90 | 196 | 14.05 | 2.52 | 96 | 58.8 | 2.9 |
| t3 + new_track_thresh 0.5 (ReID) | 96 | 13.01 | 5.50 | 29 | 17.7 | 2.8 |
| t4 ByteTrack, buffer 90, new_track 0.5 | 90 | 12.51 | 7.64 | 30 | 18.4 | 22.4 |
| t5 BoT-SORT no ReID, buffer 90, new_track 0.5 | 89 | 12.78 | 7.94 | 30 | 18.4 | 21.1 |
| t6 = t3 + appearance_thresh 0.9 | 94 | 12.88 | 6.49 | 34 | 20.8 | 3.7 |

## Rule (written after seeing the cctv3 numbers above, before any held-out evaluation)

1. Lowest probable switches / min; runs within 10 % of the best are treated as equal (t3 vs t5 differ by 1 event).
2. Among those, keep runs whose coverage (boxes/frame) is within 3 % of the best one.
3. Among those, the highest FPS.

Step 1: t3 (17.7), t4 (18.4), t5 (18.4). Step 2: best coverage t3 = 13.01; t5 12.78 (-1.8 %) kept, t4 12.51 (-3.8 %) dropped.
Step 3: t5 (~21 FPS) over t3 (~3 FPS).

## Frozen 2026-12-14 15:35 +07

| file | sha256 | role |
|---|---|---|
| configs/improved.yaml (= t5) | 3bbd3451e0197bcc108ea3d4702bc27ccec42ed55c35f1e8cbab8b4d15b8fafd | final config |
| configs/improved_reid.yaml (= t3) | ea6f0fdd9ffbf8a539e15ea99ecb8e7158b13468fa201e3a36dbd2cd84680f41 | pre-declared secondary (does ReID help?) |
| configs/baseline.yaml | 5afa049dd4bd93eb5de6a436a7a0c6e902e8b64223975258915dd4ce1c1dcb6d | reference |
| configs/trackers/botsort.yaml | 4ce2a5f53ffba2ba0bb675717665cd84df73a746cbb4cd2b4dbb4881cf95ed6e | |
| configs/trackers/botsort_reid.yaml | 72cec808017edf0bb32304159e9ba39c2935fbc3bde36c68ac33e3471398aa6b | |

Negative results kept: the ReID embedding with default BoT-SORT settings (t0) gave MORE fragmentation than BoT-SORT
without ReID (e3): 76.5 vs 50.8 probable switches/min; after tuning, ReID (t3) is equal to no-ReID (t5) at ~1/7 of the speed;
a stricter appearance threshold (t6) was slightly worse.
