# Status

Updated at the end of every session. Last update: 2026-12-29.

| Phase | State | Evidence | Next step |
|---|---|---|---|
| Setup | Done | `CLAUDE.md`, `docs/BRIEF.md`, `docs/DECISIONS.md`, this file | None |
| 1. Data and protocol | Done | `docs/PROTOCOL.md`, `docs/DATA.md`, `data/ids/sets.csv`, `reports/phase1_counts.json`, 57 tests passing on Windows on synthetic photos | None |
| 2. Two models | In progress. `old_gate` scored once, the network ships. End of phase review left | `docs/PHASE_2_PLAN.md`, `configs/phase2.toml`, `reports/phase2_frozen.json`, `reports/phase2_results.json`, runs in `D:/fundusq_work/mlflow.db` | The 3 interview questions. Question 1 was asked on 2026-12-27 and is still open |
| 3. Registry and service | Done, except the questions. The running service gives the same grades as PyTorch on 970 photos | `docs/PHASE_3_PLAN.md`, `reports/service_v2.json`, `reports/service_v3.json` | 3 interview questions |
| 4. Automated deployment | Done, except the questions. Released from GitHub without a stored key, one release blocked, one rolled back. **Removed from AWS on 2026-12-28, nothing is left** | `docs/PHASE_4_PLAN.md`, `reports/phase7_aws.json` | 3 interview questions |
| 5. Monitoring | Done, except the questions. **The alert misses its 5% false alarm rule**: 14.1% for PSI, 6.0% for KS. One live run with the dashboard worked | `docs/PHASE_5_PLAN.md`, `reports/phase5_drift.json`, `reports/phase5_live.json` | 3 interview questions |
| 6. Retraining | Done, except the questions. Both gates opened once. The model with 799 new labels passed and is live as version 3. It may partly be luck, see the plan | `docs/PHASE_6_PLAN.md`, `reports/phase6_results.json`, `reports/service_v3.json`, `reports/drift_v3.json` | 3 interview questions |
| 7. Finish | Locked test opened once: the gain holds. AWS removed. README rewritten. Code review done, 5 problems fixed. Clean-up and security check done. Public under the MIT licence since 2026-12-28, with GitHub's secret scanning and push blocking on | `docs/PHASE_7_PLAN.md`, `reports/phase7_locked_test.json`, `README.md` | The interview questions |

## Done in the phase 1 run, 2026-12-24 to 2026-12-26

- The code from the setup session passed lint, types and 40 tests on Windows with no change.
- The Kaggle terms were read, and Anurag decided that the host's permission covers this project. See `docs/DATA.md`.
- All 12,543 photos were found in `D:/retinaprep_data/eyepacs/train` and read. None was damaged.
- The first duplicate rule did not work on real photos. It was replaced, and a bug in the new one was found and fixed. Every step is under "Changes" in `docs/PROTOCOL.md`.
- 42 copies across patients were found and one of each was removed.
- A code review found that the sets step could accept pairs made by older check code. Fixed, with a test. The sets did not change.
- The `simplify` pass removed repeated code and made the detail count faster. A full pairs run with the new code gave the same `pairs.csv`, byte for byte, and the sets did not change.
- The sets step ran twice and gave the same files. A separate script found no patient and no known copy in two sets.

## Done in phase 2 so far, 2026-12-26 to 2026-12-27

- The rules for phase 2 were added to `docs/PROTOCOL.md` before any training.
- `torch` 2.14.1 with CUDA 12.6 works on the GTX 1050. Its answers match the CPU's on random data.
- The linked patient unit was added to `data/ids/sets.csv`. No photo changed set.
- 16 settings of the simple model were tried on 5 patient-grouped folds of `old_train`. Boosted trees won with a mean macro F1 of 0.790. The best logistic regression had 0.767, which is more than one standard error (0.005) lower.
- The chosen trees scored macro F1 0.819 and Reject sensitivity 0.818 on `old_validation`, before any Reject cut-off is set. This is not the final score. `old_gate` is still closed.
- Network training was timed: about 2 minutes an epoch at 224 px and at 384 px, with at most 1.3 GB of GPU memory. All 6 runs need about 3 hours at most.
- The 6 network runs finished in one try, from 23:00 to 01:28. The best epoch of each run on `old_validation`:

| Photo size | Learning rate | Seed | Best epoch | Macro F1 | Reject sensitivity, no cut-off |
|---|---|---|---|---|---|
| 224 px | 0.0001 | 1 | 2 | 0.872 | 0.831 |
| 224 px | 0.0003 | 1 | 7 | 0.869 | 0.792 |
| 384 px | 0.0001 | 1 | 5 | 0.875 | 0.870 |
| 384 px | 0.0003 | 1 | 13 | 0.882 | 0.870 |
| 384 px | 0.0003 | 2 | 10 | 0.879 | 0.903 |
| 384 px | 0.0003 | 3 | 4 | 0.863 | 0.825 |

- The four settings are within 0.013 of each other. The three seeds of the chosen setting differ by 0.019, so the choice of setting is not a finding.
- Both models are frozen in `reports/phase2_frozen.json`. With the Reject cut-offs set on `old_validation`, the trees score macro F1 0.805 and Reject sensitivity 0.903. The network scores 0.882 and 0.909. Always answering Good would be right for 68.2% of these photos.
- These scores are too hopeful, more so for the network. Its setting, its epoch and its cut-off were all chosen on `old_validation`. For the trees only the cut-off was.

### The gate result, 2026-12-27

Anurag said yes, and `old_gate` was scored once with the frozen models: 1,456 photos from 998 linked patients. The scores were worked out again from the counts with separate code and agree.

| | Always Good | Boosted trees | Network | Network minus trees (95% interval) |
|---|---|---|---|---|
| Macro F1 | 0.270 | 0.822 | 0.888 | 0.065 (0.037 to 0.095) |
| Reject sensitivity | 0.000 | 0.890 | 0.882 | -0.009 (-0.062 to 0.042) |
| Accuracy | 0.681 | 0.890 | 0.933 | 0.043 (0.027 to 0.061) |
| Brier score, lower is better | 0.637 | 0.150 | 0.107 | -0.044 (-0.064 to -0.025) |
| Calibration error, lower is better | 0.319 | 0.021 | 0.026 | 0.005 (-0.012 to 0.020) |

- **The network ships.** Both models are over the 0.85 safety floor. The network's gain is over 0.02 and its interval is above zero.
- **The network is not safer.** It caught 201 of 228 Reject photos and the trees caught 203. The gain comes from Usable photos (F1 0.796 against 0.685) and from fewer false Rejects (21 against 60).
- **The floor is passed, but not with certainty.** The rule uses the score itself. The network's interval for Reject sensitivity is 0.835 to 0.925, so the true value could be under 0.85.
- 3 Reject photos were called Good by the network, and 5 by the trees.
- The gate scores did not fall below the validation scores for macro F1. Reject sensitivity fell from 0.909 to 0.882 for the network and from 0.903 to 0.890 for the trees.
- This is about the old resolution groups only. Nothing is known yet about the new group.

### On GitHub, 2026-12-27

- The repository was private at first: https://github.com/Anurag-YadavIIH/fundus-quality-mlops
- The first CI run passed on Linux and Windows: format, lint, type check and tests.
- Before the push, the files and the full history were searched for photos, grades, model files, secrets and personal paths. None was found.
- A read of the phase 2 code after the gate found no bug that changes a result.

### Code cleanup, 2026-12-27

- The `simplify` pass removed repeated code. The settings hashes and both frozen model files are unchanged, and all tests pass on Windows. `network.py` was not touched.
- It found one mistake. The switch that turns off MLflow's usage data was set after MLflow had loaded, not before. From reading MLflow's code, nothing was sent, because every event checks the switch again. This was not checked by watching the network. The switch is now set first, with a test that failed before the fix.

### Commit IDs in the run records

Before the first push, on 2026-12-27, the AI attribution lines were removed from 7 early commit messages, and the author of those 7 was changed from Claude to Anurag, at Anurag's request. This gave every commit a new ID. The files and dates in each commit are the same. The run log and the two phase 2 reports keep the ID from the time of the run:

| ID in the records | ID in this repository | Used by |
|---|---|---|
| `84cf5da` | `b44d22b` | Simple model runs |
| `f469f68` | `aea7507` | Network runs and the freeze |
| `0716b36` | `031750f` | The gate |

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

- The fixes from the review of 2026-12-28, and the check of the drift limits of 2026-12-29, never ran on AWS. They were made after the last release and are covered by tests only.
- The size of the EyePACS test part. About 50 GB is a note in the audit repo.
- How many copies the search still misses. It is known only that all 42 copies found so far are found again.
- The 4 patients whose left and right photos look like the same photo. A person has not looked.
- A full run on another computer. The last full pairs run took 32 minutes on this laptop.

## Next

- Optional: retry the 3 phase 1 interview questions. They were asked on 2026-12-26 and closed with model answers.
- `old_gate` has been used twice, and `new_gate` and both locked test sets once. No closed photos are left, so a new claim would need new data.
