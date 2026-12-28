# Phase 7 plan: the locked test and the finish

Written on 2026-12-28, after the promotion and before the locked test was opened.

## The locked test

Two sets have never been scored by any model of this project: `old_locked_test` (1,456 photos) and `new_locked_test` (698 photos). They are opened once, together, after Anurag's yes.

**The question:** the gates were used more than once, and five models were tried on them. Do the scores of the promoted model hold on photos that played no part in any choice?

| Item | Rule |
|---|---|
| Models | Version 2, live before the retraining, and version 3, which was promoted. Both are frozen, with their cut-offs. |
| Main numbers | Macro F1 and Reject sensitivity of version 3 on each set, with 95% intervals |
| Second numbers | The change from version 2 to version 3 on each set, paired, with 95% intervals. Accuracy, Brier score and calibration error |
| Method | The same code and the same resampling of whole patients as at the gates |
| "The gain holds" | Macro F1 on `new_locked_test` is up, and the paired interval is above zero |
| "The old groups are unharmed" | The lower end of the paired interval on `old_locked_test` is above -0.05, as at the gate |

**What happens after:**

- Nothing is trained, tuned or promoted because of this result.
- If Reject sensitivity of version 3 is under 0.80 on either set, the rollback trigger in `docs/PROTOCOL.md` applies, and version 2 goes back live.
- If it is under the safety floor of 0.85 but not under 0.80, the README says so in its first section.
- If the gain does not hold, we say that the promotion may have been luck.

## The rest

1. Measure the service on AWS with drawn photos: time for one photo, cold start, and the cost of 1,000 photos.
2. Code review and clean-up of phases 3 to 7.
3. Collect the evidence, then remove everything from AWS and record it.
4. README, with the diagram, costs, limits and "How this was built". Anurag reads the draft before it is committed.
5. Going public needs its own yes, a licence, and a scan of the full history.

## What the locked test showed, 2026-12-28

Opened once, after Anurag's yes, from commit `beb7a85`. The source is `reports/phase7_locked_test.json`. Changes are paired, with 95% intervals.

| | Version 2 | Version 3 | Change |
|---|---|---|---|
| **New group**, 698 photos of 479 patients | | | |
| Macro F1 | 0.799 | 0.867 | +0.068 (0.030 to 0.110) |
| Reject sensitivity | 0.909 | 0.868 | -0.041 (-0.072 to -0.016) |
| Accuracy | 0.901 | 0.928 | +0.027 (0.009 to 0.047) |
| Brier score, lower is better | 0.134 | 0.108 | -0.027 (-0.047 to -0.007) |
| Calibration error, lower is better | 0.028 | 0.023 | -0.005 (-0.022 to 0.009) |
| **Old groups**, 1,456 photos of 997 patients | | | |
| Macro F1 | 0.885 | 0.890 | +0.005 (-0.012 to 0.022) |
| Reject sensitivity | 0.881 | 0.885 | +0.004 (-0.024 to 0.032) |
| Accuracy | 0.931 | 0.933 | +0.002 (-0.008 to 0.012) |
| Brier score, lower is better | 0.106 | 0.103 | -0.003 (-0.012 to 0.006) |
| Calibration error, lower is better | 0.025 | 0.020 | -0.005 (-0.013 to 0.007) |

By the rules written before:

- **The gain holds.** Macro F1 on the new group is up and the interval is above zero.
- **The old groups are unharmed.** The lower end of the interval is -0.012, over the limit of -0.05.
- **No rollback.** Reject sensitivity is 0.868 on the new group and 0.885 on the old ones. Both are over 0.80 and over the floor of 0.85.

What to keep in mind:

- **The retraining has a cost.** Version 3 caught 171 of the 197 Reject photos in the new group and version 2 caught 179. The interval is wholly below zero, and the gate showed the same direction. In a clinic a missed Reject photo may matter more than a better average, and macro F1 does not weigh that.
- **The floor is passed, but not with certainty.** The interval for Reject sensitivity on the new group is 0.820 to 0.915.
- **Both versions scored lower here than on `new_gate`**, by about 0.04 in macro F1. The gate score of the winner was a little hopeful, as expected. The size of the gain was not.
- **The gain comes from Usable photos.** Version 3 got 56 of 75 right and version 2 got 37.
- This does not explain why 1,397 labels did worse than 799 at the gate. That model was not tested here.

## The clean-up and the security check, 2026-12-28

**Clean-up.** Repeated code of phases 3 to 7 was removed. No result, rule or limit changed. The scores in the drift report now come from the same code as the gates, and the KS measure looks at fewer points. Both were compared with the old code: none of 3,000 random score sets and none of 5,100 windows differed in any digit. The release script was left as it is, because a change to it can no longer be tried on AWS.

**Security check.** Done before asking whether the repository may become public.

| Checked | Result |
|---|---|
| Every file in the full history: photos, model files, keys, account number, mail addresses, grades | None found. One picture is in the history, and it shows a dashboard with numbers |
| The logs of all 16 GitHub runs, which become public too | No key, account number, service address or photo name |
| The 119 pinned packages, against the public OSV list of known problems | One entry, for Pillow 13.0.0. It is used for training only, not in the service, and no fixed version exists yet. The problem is in a function that this project does not call |
| Workflows | Read-only by default. A pull request from a copy gets no secret and cannot start a release |
| The service | Checks the size and kind of a photo before it opens it. It never logs the photo or its name. It has no login, so run it on one computer only, as `compose.yaml` does |

A scan finds what it looks for. It is not a proof that nothing is there.

A second look at the whole code, just before going public, searched for unsafe loading of files, commands built from outside input, and keys in the code. It found nothing that can be exploited.

**Licence and going public.** On 2026-12-28 Anurag chose the MIT licence for the code and said yes to a public repository. The Kaggle rules say that code shared in public counts as MIT licensed anyway, see `docs/DATA.md`. The photos and the EyeQ grades keep their own terms. The trained models stay private.
