# Status

Updated at the end of every session. Last update: 2026-12-23 (UTC).

| Phase | State | Evidence | Next step |
|---|---|---|---|
| Setup | Done | `CLAUDE.md`, `docs/BRIEF.md`, `docs/DECISIONS.md`, this file | None |
| 1. Data and protocol | Code, tests and protocol done. **Real run not done** | `docs/PROTOCOL.md`, `docs/DATA.md`, 40 tests passing on Linux on synthetic photos | Run the three commands in `README.md` on the laptop |
| 2. Two models | Not started | | |
| 3. Registry and service | Not started | | |
| 4. Automated deployment | Not started | | |
| 5. Monitoring | Not started | | |
| 6. Retraining | Not started | | |
| 7. Finish | Not started | | |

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

- Kaggle terms for the EyePACS photos. The Kaggle site is blocked from the cloud session.
- What is on the D drive. It was not reachable. The audit repo points to `D:/retinaprep_data/eyepacs/train` and `D:/retinaprep_data/eyepacs/preprocessed_512`.
- The size of the EyePACS test part. About 50 GB is a note in the audit repo.
- Which PyTorch build to use on the GTX 1050. The brief says `2.3.1+cu121` worked. The audit repo's setup script pins `2.14.0` with `cu126`. To settle in phase 2.
- Number of resolution groups and duplicates among the EyeQ images. Both need the original photos.

- The CI workflow. It has never run, because nothing is pushed.
- The code on Windows. Tests ran on Linux only.
- The duplicate cut-off on real pairs. It rests on five sample photos.
- Run time on the laptop. In the cloud container one photo took about 0.06 s on one core, and comparing 12,543 random maps took about 3 s and 0.7 GB of memory.

## To finish phase 1

1. Read the Kaggle rules and fill the licence cell in `docs/DATA.md`.
2. Run `photos` and `pairs` on the laptop.
3. Look at the 40 borderline pairs.
4. Run `sets`, fill the counts in `docs/DATA.md`, and commit the ID list and report.
5. Phase review, then 3 interview questions, one at a time.

## Open questions for Anurag

1. Are the photos still in `D:/retinaprep_data/eyepacs/train`?
2. What do the Kaggle rules say about use and sharing?
