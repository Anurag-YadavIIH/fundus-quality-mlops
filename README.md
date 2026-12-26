# fundus-quality-mlops

A model that checks the quality of retinal photos, being built into a production service that watches for changes in its input.

> **Not a medical device.** This is a research project. Do not use it for clinical decisions.

## At a glance

- **What:** it grades a fundus photo, a picture of the back of the eye, as Good, Usable or Reject.
- **Question:** when photos of a kind the model has not seen start to arrive, does the monitoring notice before accuracy is known, how often is it wrong, and does retraining help?
- **Result so far:** on 1,456 held-out photos, a small neural network scored macro F1 0.888 and a simpler model 0.822. The network ships, by a rule written before training. The monitoring question is still open.
- **Status:** the data and the two models are done, which is phases 1 and 2 of 7. The service, deployment, monitoring and retraining are not built.
- **Built with:** Python, PyTorch, scikit-learn, OpenCV, MLflow, pytest and GitHub Actions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gate_dark.svg">
  <img src="docs/figures/gate_light.svg" width="760" alt="Scores of the two models on 1,456 held-out photos, with 95% intervals. Macro F1: network 0.888, boosted trees 0.822. Reject sensitivity: network 0.882, boosted trees 0.890, with the safety floor at 0.85.">
</picture>

*Macro F1 is the average score over the three grades. Reject sensitivity is the share of unusable photos that the model catches. For both, 1 is perfect.*

## In plain words

Doctors use photos of the retina to look for eye disease. A blurred or dark photo can hide it. A quality check can ask for a new photo while the patient is still there.

Such a check can fail quietly. A model trained on some kinds of photo may do worse on others, and nobody notices until someone labels new photos by hand. This project builds the check, and then tests whether automatic monitoring gives a useful and honest warning.

## What I found

| On 1,456 held-out photos | Always answer Good | Boosted trees | Network (ResNet-18) | Network minus trees (95% interval) |
|---|---|---|---|---|
| Macro F1 | 0.270 | 0.822 | **0.888** | +0.065 (0.037 to 0.095) |
| Reject sensitivity | 0.000 | **0.890** | 0.882 | -0.009 (-0.062 to 0.042) |
| Accuracy | 0.681 | 0.890 | **0.933** | +0.043 (0.027 to 0.061) |

- **The network grades better.** The gain is over the 0.02 that the rule asks for, and its interval stays above zero.
- **The network is not safer.** It caught 201 of the 228 Reject photos and the trees caught 203. It wins on Usable photos, and by wrongly rejecting fewer photos: 21 against 60.
- **The safety floor is passed, but not with certainty.** The floor is 0.85. The network scored 0.882, with an interval from 0.835 to 0.925.
- **This covers familiar photos only.** Neither model has been scored on the new kind of photo yet.

The full record is in [phase2_results.json](reports/phase2_results.json).

## Why you can trust it

- **The rules came first.** Metrics, thresholds and the shipping rule were [written down](docs/PROTOCOL.md) before any model was trained. Later changes are dated, and marked "post hoc" where data had already been seen.
- **The deciding photos were used once.** Both models were [frozen with file hashes](reports/phase2_frozen.json) and committed. Only then were they scored on this set.
- **No patient is in two sets.** Photos are split by patient, and patients who share a photo stay together. The intervals also resample whole patients.
- **Runs can be traced.** Each one records its git commit, data hashes, settings and package versions in MLflow. A run that counts is refused if there is uncommitted code.
- **The code is checked.** Tests, linting and strict type checks run on Linux and Windows. The tests use drawn retinas, never real photos.

## Worth a closer look

- **The same photo under two patient IDs.** Splitting by patient does not catch this. I compare small details, such as vessel branches, and found 42 such copies among 12,543 photos. The search may still miss some. See [the protocol changes](docs/PROTOCOL.md#changes).
- **A bug found by odd results.** A few photos seemed to match many unrelated patients. The matching could shrink a whole photo to one dot and count every detail on it. The fix and its effect are [written up](docs/PROTOCOL.md#2026-12-26-a-bug-fix-in-the-detail-count).
- **Training that survives a stop.** Each change to a training photo depends only on the seed, the epoch and its place in the epoch. A test checks that a stopped run ends like one that never stopped. See [network.py](src/fundusq/network.py).
- **A small GPU was enough.** All 6 training runs took about 2.5 hours on a GTX 1050 with 4 GB.

## How it works

```mermaid
flowchart LR
    A[EyePACS photos<br>EyeQ grades] --> B[Prepare photos<br>remove copies]
    B --> C[Split by patient]
    C --> D[Train two models]
    D --> E[Freeze, then<br>score once]
    E --> F[Registry<br>and API]
    F --> G[Deploy<br>to AWS]
    G --> H[Monitor<br>for drift]
    H --> I[Retrain,<br>promote, roll back]
    classDef planned stroke-dasharray: 5 5
    class F,G,H,I planned
```

Dashed boxes are planned and not built.

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs the right Python version. These commands run the checks and need no photos and no GPU.

PowerShell:

```powershell
$env:UV_NO_SYNC = "1"
uv sync --locked --extra cpu
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
```

On Linux, use `export UV_NO_SYNC=1` for the first line. CI runs the same commands on every push.

<details>
<summary><b>Repeat the full study</b> (needs the EyePACS photos from Kaggle)</summary>

This was run on Windows 11 with a GTX 1050. The photos are the training part of the [Kaggle competition](https://www.kaggle.com/c/diabetic-retinopathy-detection), and you must accept its terms. The code downloads the EyeQ grades and checks their hash.

Set the two paths first. The work folder must be outside the repository.

```powershell
$work = "D:\fundusq_work"
$photos = "D:\eyepacs\train"
$env:UV_NO_SYNC = "1"
uv sync --locked --extra gpu
```

**1. Make the sets**

```powershell
uv run fundusq --work $work photos --originals $photos
uv run fundusq --work $work pairs
```

The copy check leaves a few unclear pairs for a person to judge, in `review\unclear.html` in the work folder. My answers for this data are already in `data/ids/judged_pairs.csv`. Then run:

```powershell
uv run fundusq --work $work sets
```

The pairs step took about 32 minutes and needs about 2 GB of free disk space. It starts over if stopped. The photos step continues.

**2. Train the models**

```powershell
uv run fundusq --work $work simple
uv run fundusq --work $work time
uv run fundusq --work $work network
uv run fundusq --work $work freeze
```

`time` estimates the training time on your computer. `network` continues if stopped.

**3. Score them once**

```powershell
uv run fundusq --work $work gate
```

This repository already holds a result, so `freeze` and `gate` refuse to run here. To repeat the study, work in a copy, delete `reports/phase2_results.json` and commit. Then run `freeze`, commit `reports/phase2_frozen.json`, and run `gate`.

</details>

## Repository map

| Path | What it holds |
|---|---|
| [src/fundusq](src/fundusq) | The code: photo preparation, copy search, splits, both models, scoring |
| [tests](tests) | Tests on drawn retinas |
| [configs](configs) | Every setting that shapes the data and the models |
| [data/ids](data/ids) | Photo IDs, sets and hashes. No photos and no grades |
| [reports](reports) | Counts, the frozen models and the result |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | Metrics and rules, and every later change |
| [docs/DECISIONS.md](docs/DECISIONS.md) | What was decided, the other options and the reason |
| [docs/DATA.md](docs/DATA.md) | Sources, terms and counts |
| [docs/STATUS.md](docs/STATUS.md) | What is done, what is next and what is not verified |

## Status and limitations

| Phase | State |
|---|---|
| 1. Data and protocol | Done |
| 2. Two models | Trained and scored. Phase review not finished |
| 3. Model registry and API | Not started |
| 4. Automated deployment to AWS | Not started |
| 5. Drift monitoring | Not started |
| 6. Retraining and promotion | Not started |
| 7. Final evidence and teardown | Not started |

- **Resolution is only a stand-in.** The data does not name the cameras. "New kind of photo" here means a different original image size, which may reflect the camera, the site or neither.
- **The new group also has worse photos.** 28.7% of them are Reject, against 15.6% in the rest. A later drift alert may come from this and not from the image size.
- **The grades are not perfect.** In 2 of the 42 copied pairs, the same photo had two different grades.
- **The model is not shared.** The photo terms do not mention trained weights, so they stay on my computer.

## How this was built

I set the question, the rules and the scope, judged the unclear photo pairs by eye, and approved each phase and each use of held-out data. The code and documents were written with an AI assistant, Claude Code, which also ran the experiments.

## Data and credits

- **Photos:** provided by EyePACS, LLC through Kaggle. They may not be shared, so none are in this repository. Cuadros J, Bresnick G. *EyePACS: An Adaptable Telemedicine System for Diabetic Retinopathy Screening.* Journal of Diabetes Science and Technology. 2009;3(3):509-516.
- **Grades:** from [EyeQ](https://github.com/HzFu/EyeQ), under CC BY-NC-SA 4.0, for non-commercial use. Fu H, Wang B, Shen J, Cui S, Xu Y, Liu J, Shao L. *[Evaluation of Retinal Image Quality Assessment Networks in Different Color-spaces](https://arxiv.org/abs/1907.05345).* MICCAI 2019.
- **Earlier work:** some data checks and feature ideas come from my [retinal-dataset-audit](https://github.com/Anurag-YadavIIH/retinal-dataset-audit) project.
- **Licence:** none has been chosen for this code yet. The data terms above allow non-commercial research only.

## Contact

Anurag Yadav, [GitHub](https://github.com/Anurag-YadavIIH) and [website](https://ask-anurag.vercel.app/)
