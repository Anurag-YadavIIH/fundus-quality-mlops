# Status

Updated at the end of every session. Last update: 2026-12-26.

| Phase | State | Evidence | Next step |
|---|---|---|---|
| Setup | Done | `CLAUDE.md`, `docs/BRIEF.md`, `docs/DECISIONS.md`, this file | None |
| 1. Data and protocol | Done | `docs/PROTOCOL.md`, `docs/DATA.md`, `data/ids/sets.csv`, `reports/phase1_counts.json`, 57 tests passing on Windows on synthetic photos | None |
| 2. Two models | In progress. Simple model chosen, network not trained | `docs/PHASE_2_PLAN.md`, `configs/phase2.toml`, runs in `D:/fundusq_work/mlflow.db` | Anurag's yes for the 6 network runs, about 3 hours at most |
| 3. Registry and service | Not started | | |
| 4. Automated deployment | Not started | | |
| 5. Monitoring | Not started | | |
| 6. Retraining | Not started | | |
| 7. Finish | Not started | | |

## Done in the phase 1 run, 2026-12-24 to 2026-12-26

- The code from the setup session passed lint, types and 40 tests on Windows with no change.
- The Kaggle terms were read, and Anurag decided that the host's permission covers this project. See `docs/DATA.md`.
- All 12,543 photos were found in `D:/retinaprep_data/eyepacs/train` and read. None was damaged.
- The first duplicate rule did not work on real photos. It was replaced, and a bug in the new one was found and fixed. Every step is under "Changes" in `docs/PROTOCOL.md`.
- 42 copies across patients were found and one of each was removed.
- A code review found that the sets step could accept pairs made by older check code. Fixed, with a test. The sets did not change.
- The `simplify` pass removed repeated code and made the detail count faster. A full pairs run with the new code gave the same `pairs.csv`, byte for byte, and the sets did not change.
- The sets step ran twice and gave the same files. A separate script found no patient and no known copy in two sets.

## Done in phase 2 so far, 2026-12-26

- The rules for phase 2 were added to `docs/PROTOCOL.md` before any training.
- `torch` 2.14.1 with CUDA 12.6 works on the GTX 1050. Its answers match the CPU's on random data.
- The linked patient unit was added to `data/ids/sets.csv`. No photo changed set.
- 16 settings of the simple model were tried on 5 patient-grouped folds of `old_train`. Boosted trees won with a mean macro F1 of 0.790. The best logistic regression had 0.767, which is more than one standard error (0.005) lower.
- The chosen trees scored macro F1 0.819 and Reject sensitivity 0.818 on `old_validation`, before any Reject cut-off is set. This is not the final score. `old_gate` is still closed.
- Network training was timed: about 2 minutes an epoch at 224 px and at 384 px, with at most 1.3 GB of GPU memory. All 6 runs need about 3 hours at most.

## Checked in the setup session

These came from throwaway scripts that are not in this repo. Phase 1 will reproduce them with committed, tested code.

Source: https://github.com/HzFu/EyeQ at commit `1dcfabb08cd31045de1a4a3ee82e48f6833697aa`.

| Official EyeQ part | Images | Patients | Good | Usable | Reject |
|---|---|---|---|---|---|
| Train | 12,543 | 8,614 | 8,347 | 1,876 | 2,320 |
| Test | 16,249 | 12,048 | 8,471 | 4,558 | 3,220 |

- No patient ID appears in both official parts. This does not rule out the same photo under two IDs.
- The EyeQ README table differs from its own label files: it says 1,896 Usable in train (files: 1,876), and 8,470 Good and 4,559 Usable in test (files: 8,471 and 4,558). We use the files.
- Usable is 15.0% of the train part and 28.1% of the test part. The two parts are not interchangeable.
- The EyeQ README says "The code is released under" CC BY-NC-SA 4.0. It does not name the labels separately. We treat the labels as covered by the same terms.
- The EyeQ authors' published predictions on their test part, scored against their labels: accuracy 0.8800, macro F1 0.8606, Reject sensitivity 0.8674. This is an outside reference, not our result.

## Not verified

- The size of the EyePACS test part. About 50 GB is a note in the audit repo.
- How many copies the search still misses. It is known only that all 42 copies found so far are found again.
- The 4 patients whose left and right photos look like the same photo. A person has not looked.
- The CI workflow. It has never run, because nothing is pushed.
- The newest code on Linux. The tests passed on Linux in the setup session, before the duplicate check changed.
- A full run on another computer. The last full pairs run took 32 minutes on this laptop.

## Next

- Optional: retry the 3 phase 1 interview questions. They were asked on 2026-12-26 and closed with model answers.
- Phase 2 stops for Anurag's yes twice: before the full training runs, and before `old_gate` is opened.
