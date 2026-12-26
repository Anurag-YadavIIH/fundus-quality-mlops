# fundus-quality-mlops

A retinal image quality model run as a production service. It grades a fundus photo as Good, Usable or Reject.

**The question.** When photos from an unseen resolution group arrive, does the monitoring notice before accuracy is known, how often does it raise false alarms, and does retraining fix the problem?

**The result.** Not answered yet, because monitoring and retraining are not built. So far two models have been compared once on 1,456 held-out photos from the old resolution groups. A small network (ResNet-18) scored macro F1 0.888 and boosted trees on simple features scored 0.822. The gap is 0.065, with a 95% interval of 0.037 to 0.094, so the network ships by the rule written before training. It caught 88.2% of the Reject photos (95% interval 83.5% to 92.5%), no better than the trees at 89.0%. See `docs/STATUS.md`.

**The limits.** This is a research project, not a medical device. The EyeQ page gives a CC BY-NC-SA 4.0 licence for non-commercial use only, so the model cannot go into a product. The photos were provided by EyePACS, and their terms do not allow sharing them. See `docs/DATA.md`. Camera names are not provided. Image resolution is only a stand-in for camera or site.

## Run phase 1

You need [uv](https://docs.astral.sh/uv/) and the original EyePACS photos from Kaggle. This repository holds no photos and no EyeQ labels.

Keep the environment, cache and work folder on D (PowerShell):

```powershell
$env:UV_CACHE_DIR = "D:\uv\cache"
$env:UV_PYTHON_INSTALL_DIR = "D:\uv\python"
$env:UV_NO_SYNC = "1"
uv sync --extra gpu
uv run fundusq --work D:\fundusq_work photos --originals D:\retinaprep_data\eyepacs\train
uv run fundusq --work D:\fundusq_work pairs
```

Open `D:\fundusq_work\review\unclear.html` before the last step. It shows the pairs that the duplicate check could not decide. Write yes or no for each in `data/ids/judged_pairs.csv`, with the columns `image_a,image_b,same`.

```powershell
uv run fundusq --work D:\fundusq_work sets
```

This writes `data/ids/sets.csv` and `reports/phase1_counts.json`. The photos step can be stopped and started again. The pairs step starts over if stopped, and needs about 2 GB of free space in the work folder while it runs.

## Run phase 2

```powershell
uv run fundusq --work D:\fundusq_work simple
uv run fundusq --work D:\fundusq_work time
uv run fundusq --work D:\fundusq_work network
uv run fundusq --work D:\fundusq_work freeze
```

Commit `reports/phase2_frozen.json`, then score both models on `old_gate`. This works only once.

```powershell
uv run fundusq --work D:\fundusq_work gate
```

`simple` chooses the simple model. `time` estimates how long the network needs on this computer. `network` trains it, and can be stopped and started again. Runs that count need committed code. They are recorded in `D:\fundusq_work\mlflow.db`. On a computer without a suitable GPU, use `uv sync --extra cpu`.

## Checks

```powershell
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
```

Tests use drawn retinas, never real photos.

## Documents

- `docs/PROTOCOL.md`: metrics and rules, fixed before training
- `docs/DATA.md`: sources, licences and counts
- `docs/DECISIONS.md`: what was decided and why
- `docs/BRIEF.md`: the project brief

## How this was built

Anurag Yadav set the question, the rules and the scope, and approves each phase. The code and documents were written with an AI assistant, Claude Code.
