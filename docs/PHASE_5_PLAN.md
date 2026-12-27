# Phase 5 plan: monitoring and drift

Written on 2026-12-27, before any drift number was seen and before the replay sets or the new group were opened. Anurag had asked for the remaining phases to be done without a stop at each plan. Phase 5 comes before the AWS part of phase 4, because it needs no cloud and the deployed service should already have its monitoring.

## The question

When photos from an unseen resolution group arrive, does the monitoring notice, how often is it wrong on normal traffic, and how many photos does it take?

## What is built

- The service measures the ten numbers of `features.py` on each graded photo. It logs them with the grade, the confidence, the time taken and the model version. It never logs a photo or a file name.
- The service keeps these numbers for the last 200 graded photos and judges them after every 50. It compares them with `old_validation`.
- `GET /metrics` gives request counts, grades, times and the drift measures to Prometheus. Grafana shows them. All of it runs in Docker Compose on this laptop.
- Prometheus holds the alert rules: drift, server errors over 1% for 5 minutes, and p95 time over twice the baseline for 5 minutes.

New package: `prometheus-client`.

## Rules, on top of `docs/PROTOCOL.md`

| Item | Rule |
|---|---|
| Signals | The ten features, the predicted grade and the confidence (the largest of the three probabilities). KS skips the grade. |
| Population stability index | 10 bins at the tenths of the reference. Equal edges are merged. The grade has 3 bins. Half a photo is added to every bin, so that an empty bin gives no infinite value. |
| Kolmogorov-Smirnov | The largest gap between the two cumulative curves |
| A normal window | Patients drawn at random with replacement, with all their photos, until there are 200 photos. Drawing without replacement would make windows look more alike than new traffic does. |
| Thresholds | 5,000 windows from `old_replay_threshold`. Each signal gets a threshold at the same quantile, and that quantile is the lowest one at which at most 5% of windows alert on any signal. PSI and KS each get their own set. |
| False alarm rate | 5,000 windows from `old_replay_check`, with a 95% interval. The patients are split into 20 parts, one part is left out at a time, and the spread of the 20 rates gives the interval (jackknife) |
| Pass | The false alarm rate is at most 5%. If it is higher, it is reported as a miss. The thresholds are not set again. |
| Detection delay | 2,000 streams. Each starts with 200 normal photos from `old_replay_check`. At a random point between two judgements all new photos come from `new_label_pool`. The delay is the number of new photos at the first alert, or over 1,000. |
| Comparison | The same streams with normal photos only. An alert there is a false one. |

A photo that the service refuses has no numbers, so it does not enter a window. Refusals are counted for each set.

## Also reported

1. The delay when only 25% of the photos come from the new group.
2. The delay when the new photos are drawn with the same share of Good, Usable and Reject as `old_replay_check`. The new group has more Reject photos, so an alert could come from that alone.
3. Which signals raise the alert.
4. The accuracy of the model on `old_replay_check` and on `new_label_pool`. An alert shows a change. Only this shows harm.

## Changed before any drift number was seen

2026-12-27: the interval was first planned with 500 resamples of the patients. A test on random numbers showed that this is biased. A resampled set repeats some patients and misses others, so it looks less like the reference and alerts more often. In the test the interval lay above the rate itself. The jackknife does not have this problem. It includes some noise from the simulation, so it is a little too wide.

## Limits known now

- Photo size would give the new group away at once, because size is how the group is defined. It is not a signal here, and the report says so.
- The windows come from 504 patients in each replay set. The interval shows what that means.
- The window lives in the memory of one service process. It starts empty after a restart, and it would not work across several copies of the service.
- `new_label_pool` is also the pool for retraining in phase 6. The gate and the locked sets stay closed.

## What the run found, 2026-12-27

Model version 2. The source is `reports/phase5_drift.json`. The thresholds were set once and were not changed after this.

**The alert misses its own rule.** At most 5% of normal windows may alert.

| | PSI | KS |
|---|---|---|
| False alarm rate (95% interval) | 14.1% (0.8% to 27.4%) | 6.0% (1.0% to 10.9%) |
| Passes | No | No |

The false alarm rate comes from 727 photos of 502 patients. The intervals are wide for that reason. Neither rules out a true rate of 5%, and for PSI it could also be over 25%. Most false PSI alerts come from one signal, the visible area (9.5% of the windows alone).

**New photos until the first alert, median (95th percentile):**

| Photos after the change | PSI | KS |
|---|---|---|
| All photos from the new group | 49 (78) | 68 (100) |
| The same, with the old share of grades | 45 (75) | 68 (98) |
| A quarter from the new group | 128 (196) | 204 (479) |
| Normal photos only, so every alert is false | 579 (over 1,000) | over 1,000 (over 1,000) |

With the whole traffic changed, both measures alert within 100 photos in nearly every stream. The service judges only every 50 photos, so it cannot be much faster. But in normal traffic PSI raises at least one false alert within 500 photos in 45.7% of the streams, and KS in 16.0%. One alert alone is weak evidence.

The visible area is over its limit in most first alerts. That is how much of the square picture the retina fills, so it can come from how a photo was cropped.

**Did the change do harm?**

| | `old_replay_check` | `new_label_pool` |
|---|---|---|
| Macro F1 | 0.877 | 0.806 |
| Accuracy | 0.928 | 0.909 |
| Reject sensitivity | 0.881 | 0.969 |
| Refused photos | 1 | 17 |

Macro F1 is lower on the new group. Reject sensitivity is higher there. So the loss seems to be in telling the other grades apart, not in missed Reject photos. No interval was worked out for this difference. The gates in phase 6 do that.

**One live run.** 400 normal photos and then 200 from the new group went through the service in Docker, with Prometheus and Grafana watching (`scripts/live_drift.py`, `reports/phase5_live.json`). Nothing alerted on the normal photos. PSI alerted 100 photos after the change and KS after 150. This shows that the parts work together. It is one stream, so it says nothing about how often the alert is right.

![The dashboard at the end of the live run](figures/drift_dashboard.jpg)

After this run `field_found` was taken out of the dashboard. It never changes for a graded photo, so it always sits at its limit and hid the other signals. The alert rule did not change.

**What would come next (not done):** set the thresholds on more patients, or ask for two alerts in a row. Either needs fresh photos to be tested on, because `old_replay_check` has now been used.
