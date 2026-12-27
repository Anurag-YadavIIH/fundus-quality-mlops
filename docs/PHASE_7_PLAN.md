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
