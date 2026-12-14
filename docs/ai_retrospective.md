# AI retrospective

## Summary

The AI coding agent (Claude Code) writes code quickly and correctly at the syntax level. What decided the quality of this project was the person steering it: **designing the workflow, defining what "done" means, setting the rules for the experiments, and verifying every number**. Most of the code in this project was written by the agent. The direction, the stopping points and the acceptance criteria were set by me and kept under close control from start to finish. The most serious problems in the project were all found through those control mechanisms, not by the agent on its own.

## 1. How I worked with the agent

### Design the flow first, then hand out tasks

Before the agent wrote a single line, I built the project skeleton (first commit `75d0d07`). It contained the list of modules in `src/` (detector, tracker, association, evaluation, reid, failure_analysis, profiler…) and a chain of scripts in the exact order of the work: data analysis, model download, detector comparison, inference, experiments, annotation, annotation checks, evaluation, benchmark, report. This skeleton is **the flow design for the agent**. Each task only had to fill a slot whose position, inputs and outputs were already defined. The generated code therefore stayed contained, and I knew exactly which parts needed review.

### A "build → measure → fix" loop until the criteria are met

I did not hand out "write function X" but "X must satisfy condition Y", and let the agent iterate until it did: [describe your loop: the tool / command used, the stop condition, the number of iterations]. The "done" condition was always something **a machine can check**, never the agent's own claim:

- The full test suite passes. By the end there were 93 tests, including tests against reference libraries.
- Every tracking metric matches **py-motmetrics** on the real ground truth: 14 metrics × 4 runs (`scripts/crosscheck_metrics.py`).
- A re-run gives the same results as the locked reference (`scripts/check_reproduction.py`: 93/93 strict checks).
- Every input matches its sha256: videos, ground truth, model weights (`scripts/verify_inputs.py`).

### Adding the skills and tools the agent needed

When the agent lacked a capability for a step, I added a skill or a tool instead of doing the step by hand: [list the skills you added and the step each one served]. In parallel, the verification tools above were added to the repository so the agent itself could use them as the yardstick for its loop.

### Keeping control of the decision points

I did not intervene line by line, but I kept every decision that affects whether the results are correct:

| Moment | My decision | Consequence |
|---|---|---|
| The agent was running experiments on both videos | Set 10 integrity rules: tune only on cctv3, freeze the configuration before evaluating square, keep negative results, run benchmarks sequentially… | The agent stopped the test-set runs, documented the ones already made, and froze the configuration with sha256 |
| The agent had drafted a report from proxy metrics | **"stop, the report can't be written yet, the ground truth annotation hasn't been done"** | No number without ground truth went into the report |
| Ground truth was needed | Annotated in CVAT by hand: 21,235 boxes, 172 people | Real IDF1 / MOTA / IDSW / Rank-1 |
| Official experiments | Ran them on a Colab Tesla T4 and saved the environment (`reproducibility/`) | Measurements on an NVIDIA GPU that can be reproduced |
| CCTV data | Never put videos, person crops or labels in the repository | Private data protected by `.gitignore` |
| Before submission | Set a 12-point audit: no config changes, no tuning on test, no fabricated numbers, no reproducibility claim before testing | Found a metric bug and the ground-truth bias (section 2) |

## 2. When the AI wrote correct code but went in the wrong direction

This is the most valuable lesson. None of the problems below is a syntax bug. They are all problems of **direction or method**, which ordinary unit tests do not catch:

1. **Test-set leakage.** Without rules, the agent ran the ablation on the test video as well. The code was perfectly correct; the experiment was methodologically wrong. The agent only stopped once I set the rules.
2. **Reporting on a substitute metric.** The agent was ready to write a full report on a proxy metric that cannot see two people swapping IDs.
3. **A subtle metric bug.** Hungarian matching ran on the whole IoU matrix and filtered by the 0.5 threshold only afterwards, so it sometimes lost a valid match. The bug passed every initial test. It only showed up when cross-checking against py-motmetrics on real data: baseline / cctv3 has 67 ID switches, not 66.
4. **Wrong denominator.** ID switches per minute in the failure analysis were divided by the length of the whole video instead of the annotated segment (40.4 instead of 100.4 per minute).
5. **Lost evidence.** The report script used a directory-delete command and wiped the development-stage artifacts when run on Colab. It now never deletes anything; older versions are moved to `history/`.
6. **Privacy.** The agent copied person crops from the CCTV footage into the documentation folder, and 9 images reached GitHub before this was noticed.
7. **Ground-truth bias, a mistake by both human and machine.** I generated the pre-annotations with the very configuration being evaluated. As a result, 99.8 % of the ground-truth boxes on square were left unchanged, and the improved configuration's test score is inflated (IDF1 0.996). Neither the agent nor I saw this when designing the process; it was only quantified during the audit. The report states it openly instead of using the flattering number.

## 3. Principles learned

1. **"Done" must be measurable.** Every task given to an agent needs a stop condition a machine can check: tests, a comparison with a reference implementation, checksums. Otherwise the agent stops when it *believes* it is done.
2. **Set the rules before letting the agent run experiments.** The dev / test split, freezing the configuration and keeping negative results must be constraints from the start, not reminders after an incident.
3. **AI output is a hypothesis until independently verified.** Self-written evaluation code is only trustworthy once it agrees with a reference implementation on real data.
4. **The human owns the decision points, not every line of code.** My effort went into the flow design, acceptance criteria, ground truth, and the stop / go decisions.
5. **Protect data and evidence explicitly.** State clearly what must never be committed and what must never be deleted; an agent optimises for finishing the task and does not set these limits on its own.

## 4. What I would do differently

- Annotate ground truth for the dev and test segments **before** tuning, using pre-annotations from a model that is not being compared, with a second reviewer.
- Write the integrity and privacy rules into the agent's instruction file (for example `CLAUDE.md`) on day one, so every session follows them.
- Benchmark on the target hardware (NVIDIA + TensorRT) instead of estimating.

## Conclusion

AI took me from an empty project skeleton to a complete pipeline that is verified and reproducible in about two days. But the decisions that make the results **trustworthy** were mine: the dev / test split, freezing the configuration, annotating the ground truth by hand, cross-checking against reference libraries, and publishing the negative results and the bias. The biggest lesson: with an AI agent, the engineer's role shifts from writing code to **designing the system, setting the criteria, and owning the truth of the results**.
