# fundus-quality-mlops

[![CI](https://github.com/Anurag-YadavIIH/fundus-quality-mlops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Anurag-YadavIIH/fundus-quality-mlops/actions/workflows/ci.yml)

A model that checks the quality of retinal photos, run as a service through one full cycle: train, deploy, notice a change in the input, retrain, promote and roll back.

> **Not a medical device.** This is a research project. Do not use it for clinical decisions.

[Results](#what-i-found) | [How it works](#how-it-works) | [Releases](#the-releases) | [Quick start](#quick-start) | [Limits](#status-and-limitations) | [Rules set in advance](docs/PROTOCOL.md)

## At a glance

- **What:** a small neural network grades a fundus photo, a picture of the back of the eye, as Good, Usable or Reject. It ran as an API on AWS.
- **Question:** when a new kind of photo starts to arrive, does the monitoring notice before accuracy is known, how often is it wrong, and does retraining help?
- **Result:** it noticed after about 50 to 70 photos, but gave false alarms more often than the 5% I allowed. Retraining with 799 new labels raised macro F1 on the new kind of photo from 0.799 to 0.867, and missed a few more unusable photos there.
- **Why believe it:** the rules were written before the results, and the final numbers come from 2,154 photos that were scored once, at the end.
- **Built with:** Python, PyTorch, scikit-learn, ONNX Runtime, FastAPI, MLflow, Docker, GitHub Actions, AWS Lambda, Terraform, Prometheus and Grafana.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/locked_test_dark.svg">
  <img src="docs/figures/locked_test_light.svg" width="760" alt="Scores before and after retraining on the locked test, with 95% intervals. New group: macro F1 0.799 before and 0.867 after, Reject sensitivity 0.909 before and 0.868 after. Old groups: macro F1 0.885 and 0.890, Reject sensitivity 0.881 and 0.885. The safety floor is 0.85.">
</picture>

*Macro F1 is the average score over the three grades. Reject sensitivity is the share of unusable photos that the model catches. For both, 1 is perfect. The "new group" is the kind of photo that was kept out of the first training.*

## In plain words

Doctors use photos of the retina to look for eye disease. A blurred or dark photo can hide it. A quality check can ask for a new photo while the patient is still there.

| Clear | Blurred | Too dark |
|:---:|:---:|:---:|
| <img src="docs/figures/drawn_clear.jpg" width="230" alt="Drawing of a retina: a bright optic disc, a dark centre and sharp vessels"> | <img src="docs/figures/drawn_blurred.jpg" width="230" alt="The same drawing out of focus: the fine vessels are gone"> | <img src="docs/figures/drawn_dark.jpg" width="230" alt="The same drawing with too little light: little can be seen"> |

*These are drawings, made by code for this page. The real photos may not be shared.*

Such a check can fail quietly. A model trained on some kinds of photo may do worse on others, and nobody notices until someone labels new photos by hand. This project builds the check, sends it a new kind of photo, and measures whether an automatic warning is fast enough and honest enough to act on.

## What I found

### 1. The alert is fast, but it misses its own rule

I compare the last 200 photos with normal ones, using two common measures of change, PSI and KS. At most 5% of normal windows were allowed to raise an alert.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/drift_alert_dark.svg">
  <img src="docs/figures/drift_alert_light.svg" width="760" alt="False alarms in normal traffic, with 95% intervals: PSI 14.1% (0.8% to 27.4%) and KS 6.0% (1.0% to 10.9%), against a rule of 5%. New photos until the first alert, median: 49 for PSI and 68 for KS when every photo is new, 128 and 204 when a quarter are new.">
</picture>

Neither measure kept to the rule. The false alarm rate rests on 502 patients, so its interval is wide. One alert is weak evidence. It is a reason to label some new photos, not to change the model. I did not adjust the limits after seeing this. [Details](docs/PHASE_5_PLAN.md).

I also ran it live on my laptop. The service got 400 normal photos and then 200 of the new kind. No alert came during the normal ones. PSI raised one within 100 new photos, and KS within 150.

![Grafana dashboard at the end of the live run. Both drift alerts are on. The largest signal is 11.24 times its limit for PSI and 2.71 times for KS.](docs/figures/drift_dashboard.jpg)

*The Grafana dashboard at the end of that run. The lines at the middle left stay under the red limit, then rise when the new photos arrive. The bars show which signals moved: most of all, how much of the frame the retina fills.*

### 2. Retraining helped the new group and did not harm the old ones

On the locked test, macro F1 on the new group rose by 0.068 (95% interval 0.030 to 0.110). On the old groups it moved by 0.005 (-0.012 to 0.022).

### 3. It had a cost

The retrained model caught 171 of the 197 Reject photos in the new group. The one before caught 179. Sensitivity fell from 0.909 to 0.868, a change of -0.041 (-0.072 to -0.016). That is still over the floor of 0.85 that I set before training, but the interval reaches down to 0.820. For a clinic, this could matter more than the better average.

### 4. More labels were not simply better

I trained with five label budgets, and only the model with 799 labels passed the promotion rules. The one with 1,397 did worse, which should not happen, so chance played a part. Each budget was trained once. [All five results](docs/PHASE_6_PLAN.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/label_budgets_dark.svg">
  <img src="docs/figures/label_budgets_light.svg" width="760" alt="Change in macro F1 on the new group, with 95% intervals. 99 labels: +0.013. 200 labels: +0.008. 399 labels: +0.045. 799 labels: +0.064, promoted. 1,397 labels: +0.035. The rule needed at least +0.05.">
</picture>

*These changes were measured on the photos that decide a promotion. The locked test, on other photos, gave the final figure of 0.068 for the promoted model.*

### 5. A small network beat a simpler model

Before any of this, a ResNet-18 scored macro F1 0.888 on 1,456 held-out photos of the old groups, and boosted trees 0.822. Both caught about the same share of Reject photos. [Details](docs/PHASE_2_PLAN.md).

## How it works

```mermaid
flowchart TB
    subgraph laptop [My laptop]
        direction LR
        A[EyePACS photos<br>EyeQ grades] --> B[Prepare, remove copies,<br>split by patient]
        B --> C[Train and freeze<br>PyTorch, MLflow]
        C --> D[Gate<br>written rules]
        D --> E[Registry and<br>ONNX model]
        M[Monitoring<br>Prometheus, Grafana] -- drift alert --> R[Request that a<br>person approves]
        R --> C
    end
    subgraph github [GitHub Actions]
        direction LR
        F[Tests and<br>quality gate] --> G[Build image,<br>short-lived sign-in]
    end
    subgraph aws [AWS, now removed]
        direction LR
        H[next<br>trial] --> I[live]
        I -- live check fails --> J[previous release]
    end
    laptop --> github --> aws
```

The drift alert was measured on the laptop, where the real photos are. Real photos never went to AWS. The service there was tested with drawn ones.

## The releases

Each line is one run of the [release workflow](.github/workflows/release.yml). Times are UTC.

| Run | What happened |
|---|---|
| Normal release | Tried on a private address first, then live. Every check passed |
| **Blocked release** | A model without a gate result was stopped with three reasons, before anything signed in to AWS |
| **Rollback drill** | I broke a model on purpose and skipped its trial. Live at 20:14:13, check failed at 20:15:47, previous release back at 20:15:48 |
| Retrained model | Passed the gate, its trial and the live check |

**On AWS:** one drawn photo took 283 ms at the median, and 1,000 photos would cost about $0.01 without the free allowance. The first call after a pause took 4 to 10 seconds. The service was live from 27 to 28 December 2026 and is now off. [Details](docs/PHASE_4_PLAN.md).

## Why you can trust it

- **The rules came first.** Metrics, limits and the shipping, promotion and rollback rules were [written down](docs/PROTOCOL.md) before the results they decide. Later changes are dated, and marked "post hoc" where data had already been seen.
- **Deciding photos stay closed.** Models are [frozen with file hashes](reports/phase6_frozen.json) before a gate opens. The [locked test](reports/phase7_locked_test.json) was opened once.
- **No patient is in two sets.** Patients who share a photo stay together too. The intervals resample whole patients.
- **The service gives the same answers as the trained model.** On 970 photos sent to the running container, no grade differed. [Report](reports/service_v3.json).
- **The code is checked.** Tests, linting and strict type checks run on Linux and Windows. The tests use drawn retinas, never real photos.

## Worth a closer look

- **The same photo under two patient IDs.** Splitting by patient does not catch this. I compare small details, such as vessel branches, and found 42 such copies among 12,543 photos. The search may still miss some. See [the protocol changes](docs/PROTOCOL.md#changes).
- **No stored cloud keys.** GitHub signs in to AWS with a short-lived token that works only from the main branch. Its role can release this one service and nothing else. See [main.tf](infra/main.tf).
- **A small picture that needed terabytes.** A drawn file of 117 KB, very long and thin, passed the size check and then asked for 2.7 TB when it was padded to a square. A review found it, and the service now refuses it. See [grader.py](src/fundusq/grader.py). I fixed this after the last release, so it never ran on AWS.
- **Training that survives a stop.** Each change to a training photo depends only on the seed, the epoch and its place in the epoch. A test checks that a stopped run ends like one that never stopped. See [network.py](src/fundusq/network.py).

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

With Docker running and port 8000 free, this builds the service, starts it with a tiny random model and sends it drawn photos:

```powershell
uv run python scripts/try_container.py
```

The trained model is not in this repository, because the photo terms do not say whether it may be shared.

<details>
<summary><b>Repeat the full study</b> (needs the EyePACS photos from Kaggle)</summary>

This was run on Windows 11 with a GTX 1050 with 4 GB. The photos are the training part of the [Kaggle competition](https://www.kaggle.com/c/diabetic-retinopathy-detection), and you must accept its terms. The code downloads the EyeQ grades and checks their hash.

This repository already holds the results, and a step that opens held-out photos refuses to run twice. To repeat the study, work in a copy and delete the files in `reports`. Commit after each step that writes a report, because the next one refuses uncommitted changes.

Set the two paths first. The work folder must be outside the repository.

```powershell
$work = "D:\fundusq_work"
$photos = "D:\eyepacs\train"
$env:UV_NO_SYNC = "1"
uv sync --locked --extra gpu
```

| Step | Commands after `uv run fundusq --work $work` |
|---|---|
| Make the sets | `photos --originals $photos`, `pairs`, `sets` |
| Train and score two models | `simple`, `time`, `network`, `freeze`, `gate` |
| Register the winner | `register` |
| Check it in Docker | `check --originals $photos` |
| Set and test the drift limits | `replay --originals $photos --version N` |
| Retrain | `request`, then put a name and a date in `reports/phase6_request.json`, then `retrain`, `promote`, `register` |
| Final test | `locked --approved-by NAME` |

Before `check`, start the service with the folder of the registered version:

```powershell
$env:FUNDUSQ_SERVED = "$work\served\1"
docker compose up --build --wait --detach
```

The [runbook](docs/RUNBOOK.md) covers alerts, rollback and removing everything from AWS.

</details>

## Repository map

| Path | What it holds |
|---|---|
| [src/fundusq](src/fundusq) | The code: photo preparation, copy search, splits, models, service, drift, retraining, release gate |
| [tests](tests) | Tests on drawn retinas |
| [.github/workflows](.github/workflows) | Checks on every push, and the release |
| [infra](infra) | Everything on AWS, as Terraform |
| [monitoring](monitoring) | Alert rules and the Grafana dashboard |
| [scripts](scripts) | Release, teardown, live drift run, AWS timing, the figures on this page |
| [configs](configs) | Every setting that shapes the data and the models |
| [data/ids](data/ids) | Photo IDs, sets and hashes. No photos and no grades |
| [reports](reports) | Every result, as written by the code |
| [docs](docs) | [Rules](docs/PROTOCOL.md), [decisions](docs/DECISIONS.md), [data](docs/DATA.md), [runbook](docs/RUNBOOK.md), one plan with results for each phase |

## Status and limitations

All seven phases have been run. The AWS service is off. What to keep in mind:

- **Resolution is only a stand-in.** The data does not name the cameras. "New group" means a different original image size, which may reflect the camera, the site or neither.
- **The new group also has worse photos.** 28.7% of them are Reject, against 15.6% in the rest. The alert was just as fast when I matched these shares, but other differences may remain.
- **This is a replay, not real traffic.** The change was sudden and complete, or a steady quarter. A slow change was not tested, and no clinic used the service.
- **The drift window lives in memory.** It starts empty after a restart, and several copies of the service would each have their own. The alert therefore did not run on AWS as a monitored service.
- **One training run for each label budget.** The results do not show how many labels are enough.
- **The grades are not perfect.** In 2 of the 42 copied pairs, the same photo had two different grades.

## How this was built

I set the question, the rules and the scope, judged the unclear photo pairs by eye, and approved each phase and each use of held-out data. The code and documents were written with an AI assistant, Claude Code, which also ran the experiments.

## Data and credits

- **Photos:** provided by EyePACS, LLC through Kaggle. They may not be shared, so none are in this repository. Cuadros J, Bresnick G. *EyePACS: An Adaptable Telemedicine System for Diabetic Retinopathy Screening.* Journal of Diabetes Science and Technology. 2009;3(3):509-516.
- **Grades:** from [EyeQ](https://github.com/HzFu/EyeQ), under CC BY-NC-SA 4.0, for non-commercial use. Fu H, Wang B, Shen J, Cui S, Xu Y, Liu J, Shao L. *[Evaluation of Retinal Image Quality Assessment Networks in Different Color-spaces](https://arxiv.org/abs/1907.05345).* MICCAI 2019.
- **Earlier work:** some data checks and feature ideas come from my [retinal-dataset-audit](https://github.com/Anurag-YadavIIH/retinal-dataset-audit) project.
- **Licence:** the code is under the [MIT licence](LICENSE). It does not cover the photos or the grades. Their own terms, above, allow non-commercial use only.

## Contact

Anurag Yadav, [GitHub](https://github.com/Anurag-YadavIIH) and [website](https://ask-anurag.vercel.app/)
