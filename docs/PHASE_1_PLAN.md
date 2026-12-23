# Phase 1 plan: data and protocol

State: **proposed**. No code is written until Anurag says yes. The final rules go in `docs/PROTOCOL.md` before any training.

## Flow

```
EyeQ label files (pinned commit, hash checked)
        |
original photos on D drive, read only
        |
1. manifest       label, patient, eye, original width and height, file hash
2. prepare        crop to the visible field, pad to square, resize to 512 px
3. groups         resolution groups from original size only
4. duplicates     candidates, then checks, then one photo kept per cluster
5. splits         by patient, with patients who share a photo kept together
6. report         counts by split, group and label
        |
docs/DATA.md and docs/PROTOCOL.md
```

Each step reads one file and writes one file. Running it twice gives the same output. A missing or unreadable photo is listed in the report, never dropped quietly.

## Which images

Start with the official EyeQ training part: 12,543 images from 8,614 patients. It is a natural subset, not a sample we picked. Results will describe this part only.

## Splits

The "new" resolution group is taken out first. The rest is the "old" group.

| Old group set | Share | Used for |
|---|---|---|
| Train | 45% | Fitting |
| Validation | 10% | Settings, decision cut-offs, drift reference |
| Gate | 15% | Promotion rule. Can be used more than once |
| Replay | 15% | Normal traffic. Half sets alert thresholds, half measures false alarms |
| Locked test | 15% | Opened once, at the end, after approval |

| New group set | Share | Used for |
|---|---|---|
| Labelling pool | 50% | Drift replay, then labels revealed by budget |
| Gate | 25% | Promotion rule |
| Locked test | 25% | Opened once, with the old locked test |

Trade-off: the replay and gate sets leave fewer photos for training. The operating loop is the point of the project, so this is accepted.

## Choosing the new group

Written before any model exists, so we cannot pick the group that gives the best story.

1. A group qualifies with at least 800 images and at least 100 Reject images after duplicates are removed.
2. The largest group stays in training. The second largest that qualifies becomes the "new" group.
3. If none qualifies, stop and ask.

## Draft rules

These numbers are proposals. They were chosen before any of our own results.

| Item | Draft |
|---|---|
| Primary metric | Macro F1, with 95% intervals from resampling patients |
| Simple model or network | Ship the network only if macro F1 is at least 0.02 higher and the paired 95% interval is above zero |
| Reject sensitivity | At least 0.85 on the gate set. No model below this is promoted |
| Promotion after retraining, new group | Macro F1 up by at least 0.05, with the paired 95% interval above zero |
| Promotion after retraining, old group | Macro F1 drop of at most 0.02, and the paired 95% interval stays above a drop of 0.05 |
| Alert | PSI and KS on features and predictions, windows of 200 images. Any signal over its threshold raises an alert |
| Alert threshold | Set on the first half of the replay set so that at most 5% of normal windows alert, counted over all signals together |
| Rollback | Failed health check after release, over 1% server errors for 5 minutes, p95 latency over twice the baseline for 5 minutes, or Reject sensitivity under 0.80 on a labelled check |

Why 0.85: the EyeQ authors' published predictions give 0.867 Reject sensitivity on a different set of images. It is a guide, not a target we know we can meet.

## Tests, written with the code

| Area | Example checks |
|---|---|
| Labels | Bad file name, unknown grade or changed hash stops the run |
| Preparation | A wide and a square version of the same circle give nearly the same output. A black image is reported, not a crash |
| Groups | Depends on the original size only. Same input gives the same group |
| Duplicates | A re-saved copy is found. Left and right eyes of one patient are not merged. A chain A-B-C does not join A and C unless they also match |
| Splits | No patient or duplicate cluster in two sets. Same seed gives the same split. The new group never appears in an old set |
| Whole flow | Small synthetic images run end to end, twice, with identical hashes |

CI runs on synthetic images only. No EyePACS photo is ever put in the repo. The EyeQ repo itself contains five sample photos, and those stay out too.

## Known risks

- **Resolution group is not camera.** A group can also differ by site, patients and share of Reject. We will report the label mix per group.
- **The alert may see the group, not harm.** Drift and accuracy loss are different. Phase 5 must report both.
- **Replay windows are not independent.** They are drawn again and again from a limited set, so the false alarm rate has more uncertainty than the number of windows suggests.
- **Duplicates.** In the audit repo, a pixel difference cut-off alone did not separate all true pairs, and clusters chained together at full scale. Phase 1 needs a manual look at a sample of pairs.
- **Small numbers.** With about 280 Reject images in a test set, a sensitivity of 0.85 has a 95% interval of about plus or minus 4 points.

## Done when

- `docs/DATA.md`, `docs/PROTOCOL.md`, the ID lists with hashes, and the count report are committed.
- Lint, types and tests pass locally, and the CI file is ready for the first push.
- No model has been trained.
