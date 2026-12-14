# AI usage log

**Tool:** Claude Code (Claude Opus 5.5 model) in VS Code, 2026-12-13 → 2026-12-14. No other AI tool was used.

Quotes from the conversation are translated from Vietnamese; quotes that were originally in English are given as written.

## 1. Actual division of work

| Work | Author | Claude |
|---|---|---|
| Choice of assignment A3; project structure, names and roles of every module / script (first commit `75d0d07`) | ✔ | |
| `src/video.py`, `src/schemas.py`, `scripts/analyze_data.py` (contact sheet, sha256, frame sampling), `PersonDetector.__init__` | Wrote the code | Explained bugs, suggested how to write `validate_data` / `validate_box`, fixed some bugs on request |
| The rest of the pipeline: tracker, pipeline, profiler, evaluation, failure analysis, ReID evaluation, the run / evaluation / benchmark / report scripts, tests, configs | Set requirements, reviewed | **Wrote most of the code** |
| Ablation and tuning on cctv3 (Mac) | Set the dev / test split rules | Ran the experiments |
| **Ground-truth annotation in CVAT** (21,235 boxes, 172 people, 2 videos) | ✔ | Pre-annotations, import / validation tools |
| **Official experiments on Colab T4** (inference, evaluation, benchmark, ReID) | ✔ | Notebook, scripts |
| Experimental-integrity rules and audit requirements | ✔ | Carried them out |
| Report, reference list | Reviewed, decided the scope | Wrote the drafts |

## 2. Five representative exchanges

### (1) Asked only why it was wrong; the contact-sheet function was the author's own code

The author wrote all of `create_contact_sheet`: input checks, grid layout, aspect-preserving resize, captions. When the test failed, the author pasted the error and asked:

> **Author:** "explain why I'm wrong," *(test: `assert (816, 1280, 3) == (408, 1280, 3)`)*

Claude pointed out two bugs: the canvas height used `columns` instead of `rows`, and the `scale` formula. The author fixed the `rows` bug. The `scale` bug remained (`//` instead of `/`) and was fixed by Claude later.

### (2) Asked for an explanation, then fixed the `Track` class

> **Author:** "explain why this fails?" *(test `test_invalid_track_id`: DID NOT RAISE ValueError)*

Claude explained that `Track.__post_init__` only called the parent class and never checked `track_id`. The author then added the check to `src/schemas.py` without further help.

### (3) The author set the experimental-integrity rules

While Claude was running the ablation on both videos, the author required:

> **Author:** "Select the improved configuration exclusively using cctv3 development results. Do not use square evaluation results for hyperparameter tuning or model selection. Document any early test-set experiments. Freeze the final configuration before conducting the official held-out evaluation. […] Report actual measured results, including negative results."

As a result:
- Claude stopped the experiments running on square.
- The test-set experiments already run were documented (`artifacts/experiments/INTEGRITY_NOTE.md`).
- The configuration was frozen before evaluation (`artifacts/tuning/SELECTION.md`).
- Negative results were kept, for example ReID making results worse.

### (4) Stopped the report until GT existed, then annotated and ran Colab without the AI

Claude had written a draft report based on proxy metrics. The author stopped it:

> **Author:** "stop, the report can't be written yet, the ground truth annotation hasn't been done"
>
> **Author:** "no, I'll push the code to GitHub and then clone it into Colab to generate the pre-annotations"

The author then did the rest without the AI:
- Pushed the code and generated the pre-annotations on Colab.
- Corrected the labels in CVAT (6,767 boxes for cctv3, 14,468 for square).
- Ran the official inference, evaluation and benchmark on a Tesla T4.
- Saved the run environment to `reproducibility/`.

The author also decided not to put videos in the repository, since they are private CCTV data.

### (5) The author defined the audit before submission

> **Author:** "Audit IDF1, MOTA, IDSW, fragmentation, precision, recall, and Re-ID metrics against established implementations where feasible. […] Do not change frozen model configurations or hyperparameters. Do not tune on the test dataset. Do not fabricate results. […] Do not claim fresh-runtime reproducibility until it has actually been tested."

This audit found:
- The Hungarian matching bug. baseline / cctv3 changed from IDSW 66 to 67; every metric now matches py-motmetrics.
- The wrong denominator of IDSW/min in the failure analysis.
- The GT bias (report, sections 5 and 7).

## 3. Verifying the AI's output

- **Metrics:** cross-checked against py-motmetrics on the real GT (`scripts/crosscheck_metrics.py`) and by automated tests (93 tests).
- **Reproducibility:** re-evaluating the original `tracks.txt` gives the same results (`scripts/check_reproduction.py`).
- **References:** every URL in `references.md` was opened and checked on 2026-12-14.
- **Failure-case images:** reviewed visually; one wrong crop region was fixed.

## 4. Where the AI was wrong or had to redo work

- The first FPS computation included model loading time.
- Failure crops showed the wrong region.
- The ablation ran on the test video before the dev / test split rule existed.
- `generate_report.py` deleted earlier artifacts (fixed).
- Hungarian matching bug (fixed).
- Wrong IDSW/min denominator (fixed).
- Person crops were copied into `docs/`, and 9 of them reached GitHub.
