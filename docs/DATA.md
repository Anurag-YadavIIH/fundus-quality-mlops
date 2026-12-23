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

`data/ids/sets.csv` lists image ID, set, resolution group, original width and height, and the hash of each original. It does not hold grades.

## Counts from the real photos

To be filled from `reports/phase1_counts.json`.

| Item | Value |
|---|---|
| Missing or damaged photos | |
| Photos with no clear field | |
| Different original sizes | |
| Resolution groups | |
| Matching pairs across patients | |
| Duplicates removed | |
| Duplicate clusters with different grades | |
| New group | |
| Photos left out as mixed | |

## How each photo is prepared

Find the visible field, crop to it, pad to a square with black, resize to 512 px, save as JPEG at quality 95. Every group takes the same path. The aspect ratio is kept.

What this cannot remove: photos smaller than 512 px are enlarged and stay soft, and a field that is cut off at the top and bottom leaves black bars. Both can still hint at the resolution group. The report counts the enlarged photos.
