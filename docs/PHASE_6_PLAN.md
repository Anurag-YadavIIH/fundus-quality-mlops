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

## What the gates showed, 2026-12-28

Both gates were opened once, after Anurag approved the request and the five candidates were committed. `new_gate` has 699 photos of 481 patients. `old_gate` has 1456 photos of 998 patients. The source is `reports/phase6_results.json`. Changes are against the live model, with 95% intervals.

| Model | New gate, macro F1 | Change | Old gate, macro F1 | Change | New gate, Reject sensitivity | Old gate, Reject sensitivity | Passes |
|---|---|---|---|---|---|---|---|
| Live, version 2 | 0.843 | | 0.888 | | 0.975 | 0.882 | |
| 99 labels | 0.856 | +0.013 (-0.039 to 0.060) | 0.886 | -0.001 (-0.024 to 0.019) | 0.941 | 0.899 | No |
| 200 labels | 0.851 | +0.008 (-0.034 to 0.051) | 0.878 | -0.010 (-0.029 to 0.008) | 0.961 | 0.846 | No |
| 399 labels | 0.888 | +0.045 (0.004 to 0.088) | 0.884 | -0.004 (-0.022 to 0.014) | 0.926 | 0.851 | No |
| 799 labels | 0.906 | +0.064 (0.021 to 0.104) | 0.888 | +0.000 (-0.013 to 0.013) | 0.951 | 0.877 | **Yes** |
| 1397 labels | 0.877 | +0.035 (-0.010 to 0.079) | 0.891 | +0.003 (-0.017 to 0.024) | 0.926 | 0.851 | No |
| Version 2 with a new cut-off | 0.876 | +0.033 (0.012 to 0.060) | 0.876 | -0.012 (-0.025 to 0.001) | 0.971 | 0.816 | Not a candidate |

**The model with 799 new labels is promoted.** It is the only one of the five that passes all three rules. It grades the new group better and is the same on the old groups.

What to keep in mind:

- **This may partly be luck.** The model with all 1,397 labels scored lower on `new_gate` than the one with 799, and failed. More labels should not hurt. Each budget was trained once, with one seed, so the scores move by chance. Five tries at one gate also make a lucky pass more likely. The locked test gives the clean number.
- **It catches slightly fewer Reject photos in the new group.** Sensitivity went from 0.975 to 0.951, a change of -0.025 (-0.048 to -0.005). It is still far over the floor of 0.85. The gain comes from Usable photos, which version 2 often called Reject.
- **A small budget did not help.** With 100 or 200 labels there was no clear change on the new group.
- **A new cut-off alone is not a safe fix.** It helped on the new group, but Reject sensitivity on the old groups fell to 0.816, under the floor.
- **The 200-label model fell just under the floor** on the old groups, with 0.846.

**The drift limits of version 3** (`reports/drift_v3.json`) were set once, by the rule above. They miss the 5% false alarm rule as well: PSI 16.0% (2.3% to 29.7%) and KS 6.1% (1.0% to 11.3%). A full change to the new group is noticed after a median of 48 photos (PSI) and 68 (KS), almost the same as for version 2. So the watch did not get better or worse. The score of version 3 on `new_label_pool` in that report is not a test, because it trained on many of those photos.
