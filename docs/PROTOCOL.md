# Protocol

Approved by Anurag on 2026-12-23, as `docs/PHASE_1_PLAN.md`, before any model was trained and before any real photo was processed. A later change is added at the end with its date and marked "post hoc" if a result was already known.

These details were added while writing this file. Anurag approved them separately on 2026-12-23, also before any training and before any real photo was processed: the calibration metrics, 2,000 bootstrap samples, `old_validation` as the drift reference, KS not used for the predicted grade, and the duplicate cut-off of 0.40.

Numbers used by the code are in `configs/phase1.toml`.

## Sets

One patient is in one set only. Patients who share a photo are kept together.

| Set | Share | Used for |
|---|---|---|
| `old_train` | 45% of old | Fitting |
| `old_validation` | 10% of old | Settings, decision cut-offs, drift reference |
| `old_gate` | 15% of old | Promotion rule |
| `old_replay_threshold` | 7.5% of old | Setting alert thresholds |
| `old_replay_check` | 7.5% of old | Measuring false alarms |
| `old_locked_test` | 15% of old | Opened once, after approval |
| `new_label_pool` | 50% of new | Drift replay, then labels revealed by budget |
| `new_gate` | 25% of new | Promotion rule |
| `new_locked_test` | 25% of new | Opened once, with `old_locked_test` |

Photos marked `duplicate`, `mixed` or `unusable` are not used. A patient, or a set of linked patients, with photos in both the new and an old group is `mixed`.

## Choosing the new group

1. A group qualifies with at least 800 images and at least 100 Reject images. Count after duplicates are removed and before mixed photos are left out.
2. The largest group stays in training. The next largest that qualifies is the new group.
3. If none qualifies, stop and ask.

## Metrics

- **Primary:** macro F1 over Good, Usable and Reject.
- **Safety:** sensitivity for Reject. This is the share of true Reject photos that the model calls Reject.
- **Calibration:** Brier score, and expected calibration error with 10 equal-width bins on the top probability.
- **Intervals:** 95%, from 2,000 bootstrap samples of linked patient units. Two models are compared on the same samples, so the interval is for the paired difference.

## Rules

| Decision | Rule |
|---|---|
| Network or simple model | Compared on `old_gate`. Ship the network only if macro F1 is at least 0.02 higher and the paired interval is above zero. Otherwise ship the simple model. |
| Safety floor | Reject sensitivity of at least 0.85 on `old_gate`. After retraining, also on `new_gate`. A model below this is never promoted. |
| Promotion after retraining, new group | On `new_gate`, macro F1 up by at least 0.05 and the paired interval above zero. |
| Promotion after retraining, old group | On `old_gate`, macro F1 down by at most 0.02, and the lower end of the paired interval above -0.05. |

If no model reaches the safety floor, nothing is promoted and we say so. The cut-off for calling Reject may be tuned, on `old_validation` only.

The gate sets are used more than once, so gate scores can drift upwards. The locked test gives the final, clean number.

## Drift alert

| Item | Rule |
|---|---|
| Measures | Population stability index and the Kolmogorov-Smirnov statistic, judged separately |
| Signals | Each input feature, predicted grade and confidence. KS is not used for the predicted grade, which has only three values |
| Reference | `old_validation` |
| Window | 200 images |
| Alert | Any signal is over its threshold |
| Threshold | Set on `old_replay_threshold`, so that at most 5% of normal windows alert, counted over all signals together |
| Accepted false alarm rate | 5% of windows, measured on `old_replay_check` |
| Detection delay | Images from the new group seen before the first alert, over many random orders |

Windows are drawn again and again from a limited set of photos. The report must say how many different photos and patients stand behind the false alarm rate. An alert shows that the input changed. It does not show harm, so the accuracy change is reported next to it.

## Rollback

Go back to the previous version if any of these happens:

- the health check fails after a release
- more than 1% of requests end in a server error for 5 minutes
- p95 latency is over twice the baseline for 5 minutes
- Reject sensitivity is under 0.80 on a labelled check

## Duplicates

**This rule was replaced on 2026-12-25. See "Changes".** The first version is kept below as it was approved.

A pair counts as the same photo at a structure score of 0.40 or more. The score compares local contrast after undoing a small shift.

This cut-off was set on five sample photos from the EyeQ repo, so it is a starting point. On those, altered copies of one photo scored 0.41 or more, except one very dark photo that was darkened further and scored 0. Different or mirrored eyes scored 0.20 or less. Before the sets are made, a person checks the 40 pairs nearest the cut-off. If the cut-off has to move, it moves before training and the change is written below.

Not covered: the same eye photographed twice, a copy turned by several degrees, and photos too dark to show structure.

## Changes

### 2026-12-26: rules for phase 2

Approved by Anurag on 2026-12-26, as part of `docs/PHASE_2_PLAN.md`, before any model was trained. They fill gaps. No earlier rule changed.

- **Reject cut-off.** A photo is called Reject when its Reject probability is at or above the cut-off. Otherwise it gets the larger of Good and Usable. Of all cut-offs with Reject sensitivity of at least 0.90 on `old_validation`, the one with the best macro F1 is used. Both models follow this rule.
- **Order of the rules.** The safety floor comes first, then the comparison. If only one model passes the floor, that one ships. If neither does, neither ships.
- **Brier score.** The sum of squared errors over the three grades, averaged over photos.
- **Calibration** is measured and not corrected.
- **Baseline.** The scores for always answering Good are reported too.
- **Seeds.** The chosen network setting is trained with 3 seeds. The first seed is the candidate, whatever the others score.
- **Simple model.** The best mean macro F1 over 5 patient-grouped folds of `old_train` wins. If logistic regression and boosted trees are within one standard error, logistic regression wins.
- **Closed sets.** Phase 2 uses `old_train`, `old_validation` and `old_gate` only. The gate is scored once for each frozen model, after Anurag's yes.

### 2026-12-26: a bug fix in the detail count

Made after seeing the second run of the search, before any set was created and before any training. The limits of 57 and 133 did not change.

**The bug.** The check looks for one shift, turn and zoom that places the details of one photo on the other. If many details picked the same partner, it could shrink a whole photo to one dot, at zoom 0, and count every detail on that dot. This gave up to 235 false points.

**How it was found.** The same few photos kept matching unrelated patients. Of the 33 unclear pairs in the first run, Anurag called 30 different and 3 the same, before the bug was known. The 30 all had zoom 0. The 3 had a zoom near 1.

**The fix.** Each detail can be used only once, and the zoom must be between one half and double.

**The effect.** On 442 real pairs, the 42 with a normal zoom and 58 or more details still have 115 or more. All others have 59 or fewer.

### 2026-12-25: a first screen that allows for a shift

Approved by Anurag on 2026-12-25. **Post hoc for the duplicate pairs**, like the change below. It was made before any set was created and before any training.

**Why.** The first screen compared photos in a fixed position, so it missed copies that are shifted. Checking the other eyes of patients who already shared a copy found 7 copies that it never picked. Two more copies scored under 0.30.

**The new rule.** It replaces rules 1 and 5 of the change below. Rules 2, 3 and 4 stay as they are.

1. Each photo is compared with every photo of the other patients, at every shift up to about 15% of its width. Its 5 best partners get the detail check. There is no lowest score.
2. If two patients share a pair with 58 or more details, all pairs between their photos get the detail check too.
3. Written before the run: if a copy is found only as a 4th or 5th best partner, 5 is raised to 10 and the search is repeated.

**First run, 2026-12-25.** It checked 55,097 pairs and found all 36 known copies and 6 new ones. 33 pairs were unclear. One new copy was found only as a 4th best partner, so rule 3 applied and 5 became 10. Written before the second run: the search stops at 10. Copies found only as 6th to 10th best partner are counted and reported, as a sign of how many may still be missed.

**What the test showed.** On 36 known copies the new screen ranked 34 first, against 30 for the old one. Most of the 36 were found by the old screen, so the fair part is the 7 it missed: the new screen ranked 5 of them first. Rule 2 covers the other 2, but those 7 were found with that same rule, so this is not independent proof.

**Second run, 2026-12-26: a bug.** It checked 108,330 pairs and gave 49 copies and 65 unclear pairs. A few photos matched many unrelated ones, which real copies do not do. The detail count had a bug, described in the next change. The copy found as a 4th best partner was one of these false matches, so 5 was enough after all. We keep 10, because it only checks more. The counts from these two runs are not used.

**Final run, 2026-12-26, with the bug fixed.** It checked 108,233 pairs. 39 had 133 or more details. 5 were unclear, and Anurag had already judged all of them: 3 the same, 2 different. That gives 42 copies. No pair had between 60 and 114 details. No copy was found only as a 3rd to 10th best partner. 40 came from the screen and 2 only from the other-eye rule.

**Not covered.** Copies that are strongly turned or zoomed, mirrored copies, and photos too dark to show details, unless rule 2 reaches them.

### 2026-12-25: a second check decides duplicates

Approved by Anurag on 2026-12-25. **Post hoc for the duplicate pairs:** the rule and its numbers were chosen after seeing pairs from the real photos. It was made before any set was created and before any training.

**Why.** On the real photos the structure score did not separate copies from other pairs. 1,267 pairs reached 0.40, with no gap in the scores, and one photo matched 71 others. Anurag looked at the 40 pairs nearest the cut-off and found them to be different photos. A later blind check showed that one of the 40 was a real copy.

**The new rule.**

1. The structure score only picks candidates. Every pair at 0.30 or more gets the second check.
2. The second check finds small details in both photos, such as vessel branches, and counts how many line up after one shift, turn and zoom.
3. 133 or more details: the same photo. 57 or fewer: not the same photo.
4. From 58 to 132: a person judges the pair, without seeing any score. The answers are in `data/ids/judged_pairs.csv`. The sets step stops if an answer is missing.
5. If copies turn up at scores from 0.30 to 0.35, the 0.30 is lowered and the search is repeated. (One did, at 0.335. The change above followed.)

**Where the numbers come from.** Among the 1,267 pairs, 1,242 had 57 details or fewer, 25 had 133 or more, and none were between.

**How it was checked.** Anurag judged 16 pairs with the scores hidden, and agreed with the second check on all 16: 8 the same and 8 different. The pairs were picked on purpose to be hard, not at random, so this is not an error rate.

**Not covered.** Copies that the first screen never picks, mirrored copies, and photos too dark to show details. The same eye photographed twice may also count as the same photo if its vessels line up.
