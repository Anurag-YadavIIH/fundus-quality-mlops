# Phase 6 plan: retraining

Written on 2026-12-27, before the new group was opened, before any drift number was seen and before any retraining.

## The question

How many labelled photos from the new group does it take to fix the model, if it needs fixing, without making it worse on the old groups?

## Flow

```
drift alert  ->  a retraining request  ->  Anurag approves  ->  labels are revealed, budget by budget
     ->  train  ->  gates  ->  the promotion rule  ->  register, check, go live
```

New photos arrive without labels in real life. **We imitate a labelling step** by revealing EyeQ labels for a limited number of photos from `new_label_pool`. The report says so.

## Training

| Item | Rule |
|---|---|
| Budgets | 100, 200, 400, 800 and all photos of `new_label_pool`. Whole patients in one fixed random order, so each budget holds the smaller ones. |
| Use of the labels | One patient in five goes to choosing the epoch and the cut-off. The rest go to fitting. The budget counts both. |
| Fitting | `old_train` plus the revealed photos |
| Choosing | `old_validation` plus the revealed photos kept for choosing |
| Network | The same as the live one: ResNet-18 from ImageNet weights, 384 px, rate 0.0003, seed 1, at most 15 epochs, stop after 5 without a gain. No new settings are searched. |
| Reject cut-off | The phase 2 rule: sensitivity of at least 0.90 on the choosing photos, then the best macro F1 |

Expected time: about 2 to 3 minutes an epoch, so at most about 40 minutes a budget and 3 hours in all. It can be stopped and started again.

## Promotion

The rules in `docs/PROTOCOL.md` do not change:

1. Reject sensitivity of at least 0.85 on `old_gate` and on `new_gate`.
2. On `new_gate`, macro F1 up by at least 0.05, and the paired interval above zero.
3. On `old_gate`, macro F1 down by at most 0.02, and the lower end of the paired interval above -0.05.

All are measured against the live model. **The smallest budget that passes all three is promoted.** If none passes, nothing is promoted and we say so. All five are frozen before the gates are opened, and all five are reported.

Looking at five models on the same gates makes a lucky pass more likely. The locked test in phase 7 gives the clean number for the promoted one.

## Also reported

- The live network with only a new cut-off, chosen with all the revealed labels. It is the cheapest fix, so it should be known how far it gets. It is not a candidate.
- Scores before and after on both gates, with intervals.

## Drift limits for a promoted model

Written on 2026-12-27, while the candidates were training and before any gate was opened.

Two of the watched signals, the confidence and the grade, come from the model. So a promoted model needs its own limits. They are set once, by the same rule and with the same photos as for version 2: the reference is `old_validation` and the limits come from `old_replay_threshold`. The result goes to `reports/drift_v3.json`.

- The watch still asks "is this different from the old groups?". So it will keep alerting on the new group after the promotion, although the model has learned it. Moving the reference to a mix of both groups is a later step: it needs a rule for the mix, and fresh photos to test it.
- `old_replay_check` has been used before. The false alarm rate is reported again, but it is not a fresh test.
- The limits are not changed because of what this run finds.

## What needs Anurag's yes

The retraining request, which also opens `new_gate` for the first time and `old_gate` for the second.
