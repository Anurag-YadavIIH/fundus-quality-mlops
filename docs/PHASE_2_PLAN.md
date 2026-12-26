# Phase 2 plan: two models

State: **approved** by Anurag on 2026-12-26, before any phase 2 code was written and before any model was trained. Kept as it was approved. The rules now live in `docs/PROTOCOL.md`.

## The question

Is a small network clearly better than a simple model on hand-made features, for photos like those in training? If not, the simple model ships.

## Flow

```
data/ids/sets.csv + prepared photos + EyeQ grades
        |
1. features       10 numbers for each photo, saved in the work folder
2. simple model   settings chosen by patient-grouped cross-validation on old_train
3. network        settings chosen on old_validation
4. cut-off        when to call Reject, chosen on old_validation, same rule for both
5. freeze         both models, settings and cut-offs committed and shown to Anurag
6. gate           both scored once on old_gate, after Anurag's yes
        |
reports/phase2_results.json, and every run in MLflow
```

## Which sets are used

| Set | In phase 2 |
|---|---|
| `old_train` | Fitting |
| `old_validation` | Network settings, when to stop training, Reject cut-off |
| `old_gate` | Scored once for each frozen model |
| All others | Closed. The code refuses to load them. |

The new group is not scored in this phase, so nothing here is chosen with it in mind.

## The simple model

**Features.** Measured on the prepared 512 px copy, inside the visible field. The list is fixed before any fitting. The same numbers become drift signals in phase 5.

| Idea | Features |
|---|---|
| Sharpness | Variance of the Laplacian; Tenengrad; contrast at vessel scale |
| Light | Mean brightness; share of very dark pixels; share of very bright pixels; evenness of the light |
| Contrast | Spread of brightness |
| Field | Visible area; whether a clear field was found |

**Models tried.** Logistic regression, and gradient boosted trees. Each has a short list of settings, with and without class weights. The best mean macro F1 over 5 folds wins. If the two are within one standard error, logistic regression wins, because it is easier to explain.

## The network

| Choice | Proposal | Why |
|---|---|---|
| Model | ResNet-18, starting from ImageNet weights | Small and well known. It should fit in 4 GB. |
| Settings tried | 224 px or 384 px input, and two learning rates: 4 runs | Shrinking a photo hides blur, so size may matter |
| Changes to training photos | Flips and small turns only | Added blur, brightness or cropping would change the true grade |
| Loss | Cross-entropy with class weights | Good is 68% of the training photos |
| Stopping | Best macro F1 on `old_validation`, at most 15 epochs | |
| Precision | Full, not mixed | Simplest to trust on this GPU. Changed only if memory runs out. |
| Repeats | The chosen setting is trained with 3 seeds | Shows how much luck matters. The first seed is the candidate, whatever the others score. |

Every run saves a checkpoint after each epoch and can resume.

**Time.** Not known yet. A few steps are timed first, then Anurag sees the estimate and says yes before the full runs. If all 6 runs need more than about 10 hours, we stop and choose: smaller input, fewer runs, or a Kaggle GPU. No photo is uploaded in any case.

## Rules to add to the protocol before any training

The approved rules stay as they are. These fill gaps in them.

| Item | Proposal | Why |
|---|---|---|
| Reject cut-off | Call Reject when its probability passes the cut-off. Otherwise take the larger of Good and Usable. Of all cut-offs with Reject sensitivity of at least 0.90 on `old_validation`, take the one with the best macro F1. | The floor on the gate is 0.85. With 154 Reject photos in validation and 228 in the gate, chance alone moves the score by about 3 points, so we aim higher. |
| Order of the rules | Safety floor first. Then the comparison. If only one model passes the floor, that one ships. If neither does, neither ships. | The protocol does not say what happens when only one passes. |
| Brier score | Sum of squared errors over the three grades, averaged over photos | There is more than one definition |
| Calibration | Measured, not corrected | Correcting it is an extra step that no rule needs yet |
| Baseline | Always answering Good is reported too | Shows what the scores mean |

## MLflow

- It runs only on this laptop. Records go in one SQLite file and one folder in `D:\fundusq_work`, never in the repo.
- Each run stores the hashes of `sets.csv`, the labels and the settings, plus the git commit, package versions, seed, scores and time.
- A run that counts is refused if there are uncommitted code changes.
- MLflow sends usage data by default. We switch that off in the code.

## One small change to phase 1 output

Cross-validation and the intervals both need to know which patients are linked by a shared photo. `sets.csv` does not record this. I propose one more column, `unit`. The set of every photo stays the same, and a test checks that. The file's hash changes, so `reports/phase1_counts.json` changes too.

## What gets installed

All of it goes on the D drive. The versions were looked up on 2026-12-26, but nothing has been tried yet.

| Package | Version | Note |
|---|---|---|
| scikit-learn | 1.10.0 | |
| mlflow | 3.19.0 | The full package, because the small one leaves out the database part |
| torch | 2.14.1, CUDA 12.6 build | 2.6 GB download. 2.14 is the last version with a build for this GPU. |
| torchvision | 0.29.1, CUDA 12.6 build | |
| ResNet-18 weights | From download.pytorch.org | 47 MB, hash checked |

The first step is a small test on the GTX 1050. If the new build fails, we fall back to `torch==2.3.1+cu121`, which worked before. That version is older than our numpy, so it may need changes. CI uses the CPU build, so it does not download 2.6 GB.

## Tests, written with the code

| Area | Example checks |
|---|---|
| Features | More blur lowers sharpness. A darker photo lowers brightness. A black photo gives numbers, not a crash. |
| Set guard | Asking for a closed set stops the run |
| Cross-validation | No linked patients in both sides of a fold |
| Scores | Macro F1, sensitivity, Brier and calibration error match small examples worked out by hand |
| Intervals | Whole patients are drawn, not single photos. Two equal models give a difference of zero. |
| Cut-off | Picks the right value on a small example, and never reads the gate |
| Network | Learns a few synthetic photos by heart. A stopped run that resumes ends like one that never stopped. |
| MLflow | A run holds the hashes and the commit. A dirty repo is refused. |
| Whole flow | Tiny synthetic run from features to results, on the CPU |

## Known risks

- **The gate may not settle it.** It has 1,456 photos, 236 Usable and 228 Reject. A real gain of only 0.02 could have an interval that includes zero. Then the simple model ships, as the rule says.
- **Validation is used for several choices.** Its scores will look a little too good. Only the gate scores are used for the decision.
- **Memory.** The laptop has 8 GB and little of it free. Other programs should be closed during training.
- **Visible area can hint at the resolution group.** The new group has another shape. That can help the drift alert for the wrong reason, so phase 5 must report each signal alone.
- **The labels are not perfect.** 2 of the 42 copies got a different grade from their twin.
- **Weights.** The photo terms do not mention sharing trained weights, so weights stay on the laptop.

## Where we stop and ask

1. Now: this plan, the rules above and the downloads.
2. After timing a few steps: the full training runs.
3. After the freeze: opening `old_gate`.

## Done when

- Both models are scored on `old_gate`, with 95% intervals from resampling linked patients, and the written rule names the one that ships.
- Every run is in MLflow, and `reports/phase2_results.json` is committed. No weights, photos or grades are committed.
- Lint, types and tests pass. The phase review and 3 interview questions are done.

Not in this phase: the model registry, ONNX, the service, any cloud, the new group and the locked test.

## Sources

- PyTorch builds for older GPUs: https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432
- CPU and GPU builds in one project: https://docs.astral.sh/uv/guides/integration/pytorch/
- MLflow storage: https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/
- MLflow usage data: https://mlflow.org/docs/latest/community/usage-tracking/
- Grouped cross-validation: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
