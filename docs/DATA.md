# Data

A blank cell means the number has not been measured yet.

## Sources

| | EyeQ labels | EyePACS photos |
|---|---|---|
| Source | https://github.com/HzFu/EyeQ, commit `1dcfabb08cd31045de1a4a3ee82e48f6833697aa` | https://www.kaggle.com/c/diabetic-retinopathy-detection |
| File | `Label_EyeQ_train.csv`, SHA-256 `34f39f8923f62a13fcaeccef7e5da7ec607b45805e7736042fa274b2731b9480` | EyePACS training part |
| Licence | CC BY-NC-SA 4.0, non-commercial use only. The page says "The code is released under" it and does not name the labels. We treat the labels the same way. | Kaggle competition rules, plus the host's permission for research use with credit. No redistribution. See "Terms for the EyePACS photos" below. |
| In this repo | No. The code downloads the file and checks its hash. | No. Never. |

Paper: Huazhu Fu, Boyang Wang, Jianbing Shen, Shanshan Cui, Yanwu Xu, Jiang Liu, Ling Shao, "Evaluation of Retinal Image Quality Assessment Networks in Different Color-spaces", MICCAI 2019, https://arxiv.org/abs/1907.05345.

## Terms for the EyePACS photos

Read on Kaggle on 2026-12-24 by Claude Code, at Anurag's request. This is our reading, not legal advice.

| Question | What the source says | Where |
|---|---|---|
| Use, written rules | Use is limited to "the purpose and duration of the Competition", unless the competition website permits more. The competition closed in July 2015. | [Rules](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/rules), section "Data" |
| Use, host's permission | Jorge, marked "Competition Host", answered that the data may be used for research and publications if EyePACS is credited. | Discussions [139291](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/discussion/139291) and [141968](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/discussion/141968) |
| Sharing | The photos may not be passed on, copied to others or published. People who have not accepted the rules must be kept from them. | Rules, section "Data", and the [Data page](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/data) |
| Code | Code based on the data may be shared publicly, not privately. Public sharing counts as MIT licensed. | Rules, section "Code sharing" |

**What we conclude.** This project is non-commercial research, so we rely on the host's permission. The written rules alone would not allow it, because the competition is over.

**Decision, Anurag, 2026-12-24.** The host's permission covers this project. It is a forum reply and not a formal licence, and it does not mention portfolio projects or a running service.

**What we do because of it.**

- Photos, prepared copies and review sheets stay on the laptop. The repo holds only IDs, sizes and hashes.
- Every report, and the README before the repo goes public, credits EyePACS, LLC and cites: Cuadros J, Bresnick G. EyePACS: An Adaptable Telemedicine System for Diabetic Retinopathy Screening. Journal of Diabetes Science and Technology. 2009;3(3):509-516.

**Still open.** The host's posts do not mention publishing trained weights, a public demo, or commercial use. Ask before doing any of these. The rule on private code sharing should be checked before anyone else is given access to a private repo.

## What we use

The official EyeQ training part: 12,543 images from 8,614 patients. Good 8,347, Usable 1,876, Reject 2,320. It was chosen because all its photos come from one EyePACS part, so no second large download is needed. Results will describe this part only. In the official EyeQ test part 28.1% of images are Usable, against 15.0% here, so the two parts are not interchangeable.

## What the repo holds

`data/ids/sets.csv` lists image ID, set, resolution group, original width and height, the hash of each original, and the linked patient unit. Patients who share a photo have the same unit. The unit was added on 2026-12-26 for phase 2, and no photo changed set. The file does not hold grades.

## Counts from the real photos

From `reports/phase1_counts.json`, made on 2026-12-26. The duplicate check was changed after seeing real pairs, before the sets were made. See "Changes" in `docs/PROTOCOL.md`.

| Item | Value |
|---|---|
| Missing or damaged photos | 0 of 12,543 |
| Photos with no clear field | 23 |
| Photos enlarged to reach 512 px | 11 |
| Different original sizes | 28 |
| Resolution groups | 18 |
| Matching pairs across patients | 42 |
| Duplicates removed | 42 |
| Duplicate clusters with different grades | 2 of 42 |
| New group | 2592x1944: 2,798 photos, 801 Reject, before duplicates are removed |
| Photos left out as mixed | 0 |

| Set | Photos | Patients | Good | Usable | Reject |
|---|---|---|---|---|---|
| `old_train` | 4,368 | 2,999 | 2,981 | 700 | 687 |
| `old_validation` | 971 | 667 | 662 | 155 | 154 |
| `old_gate` | 1,456 | 998 | 992 | 236 | 228 |
| `old_replay_threshold` | 728 | 504 | 494 | 121 | 113 |
| `old_replay_check` | 728 | 504 | 497 | 121 | 110 |
| `old_locked_test` | 1,456 | 999 | 998 | 232 | 226 |
| `new_label_pool` | 1,397 | 962 | 842 | 155 | 400 |
| `new_gate` | 699 | 481 | 416 | 79 | 204 |
| `new_locked_test` | 698 | 479 | 426 | 75 | 197 |

**What to keep in mind.**

- The new group is not only a different size. 28.7% of its photos are Reject, against 15.6% in the old groups. So a drift alert may come from the change in quality, not from the resolution.
- The 2592x1944 group has a different shape from most others (4:3, not 3:2). The prepared copies keep the aspect ratio, so this can show.
- Two of the 42 copies got a different grade from their twin. The labels are not perfect.
- 4 patients have a left and a right photo that look like the same photo (133 or more matching details), and 6 more are unclear. A person has not looked at them, and they were not removed. They cannot cross sets, because a patient stays in one set.
- Some copies may still be missed. We did not measure how many.

## How each photo is prepared

Find the visible field, crop to it, pad to a square with black, resize to 512 px, save as JPEG at quality 95. Every group takes the same path. The aspect ratio is kept.

What this cannot remove: photos smaller than 512 px are enlarged and stay soft, and a field that is cut off at the top and bottom leaves black bars. Both can still hint at the resolution group. The report counts the enlarged photos.
