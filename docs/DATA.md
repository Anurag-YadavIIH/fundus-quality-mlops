# Data

A blank cell means the number has not been measured yet.

## Sources

| | EyeQ labels | EyePACS photos |
|---|---|---|
| Source | https://github.com/HzFu/EyeQ, commit `1dcfabb08cd31045de1a4a3ee82e48f6833697aa` | https://www.kaggle.com/c/diabetic-retinopathy-detection |
| File | `Label_EyeQ_train.csv`, SHA-256 `34f39f8923f62a13fcaeccef7e5da7ec607b45805e7736042fa274b2731b9480` | EyePACS training part |
| Licence | CC BY-NC-SA 4.0, non-commercial use only. The page says "The code is released under" it and does not name the labels. We treat the labels the same way. | **Not verified.** Kaggle was blocked from the session that wrote this. Read the rules before using the photos. |
| In this repo | No. The code downloads the file and checks its hash. | No. Never. |

Paper: Huazhu Fu, Boyang Wang, Jianbing Shen, Shanshan Cui, Yanwu Xu, Jiang Liu, Ling Shao, "Evaluation of Retinal Image Quality Assessment Networks in Different Color-spaces", MICCAI 2019, https://arxiv.org/abs/1907.05345.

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
