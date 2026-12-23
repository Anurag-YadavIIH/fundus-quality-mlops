# Project brief: fundus-quality-mlops

Written by Anurag Yadav. Saved word for word on 2026-12-23. The working rules are in `CLAUDE.md`.

This file is not edited when facts change. Corrections go in `docs/DECISIONS.md` and `docs/STATUS.md`.

| GitHub setting | Value |
|---|---|
| Repository | `fundus-quality-mlops` |
| Description | A retinal image quality model run as a production service: tracking, automated deployment, drift monitoring, retraining and rollback |
| Topics | `mlops`, `mlflow`, `drift-detection`, `model-monitoring`, `fastapi`, `terraform`, `medical-imaging`, `pytorch` |
| Visibility | Private at first |

## Project brief

**Problem.** Blurred or dark retinal photos lead to wrong readings and repeat visits. A quality check at the camera helps, but a model trained on one set of cameras can fail quietly when a clinic buys a new one.

**What we are building.** A small model that grades a fundus photo as Good, Usable or Reject, and the full system around it: experiment tracking, model registry, automated deployment, monitoring, retraining and rollback.

**The question to answer.** When photos from an unseen camera group arrive, does the monitoring notice before accuracy is known, how often does it raise false alarms, and does retraining fix the problem?

**Why it matters for my career.** Running and monitoring models is the biggest gap in my portfolio. The operating loop is the point here, not a record accuracy.

## Data

- **Labels:** EyeQ (https://github.com/HzFu/EyeQ), 28,792 images graded Good, Usable or Reject. Its page gives a CC BY-NC-SA 4.0 licence, for non-commercial use only. State this in the README. The model cannot go into a product.
- **Images:** the original EyePACS photos from Kaggle. Check their terms too. Never redistribute them.
- The labelled EyePACS training part alone is about 32.6 GB. Look on my D drive before downloading anything, because I used it in an earlier project. Ask me before any large download.
- Save a resized copy for training, but record the original width and height first. They are needed for the camera groups.

**Traps I already know from my `retinal-dataset-audit` project**
- Two photos can belong to one patient. Derive the patient from the file name and split by patient. Check the official EyeQ split for patient overlap instead of trusting it.
- EyePACS contains the same photo under different patient IDs. Splitting by patient does not catch this, so remove duplicates first.
- Camera names are not provided. Image resolution is only a stand-in for camera or site, not the truth. Call it "resolution group" everywhere.
- Differences between groups can come from resizing and cropping, not from the camera. Push every group through the same preparation.

Reuse ideas from `retinaprep.quality` (`variance_of_laplacian`, `tenengrad`, `exposure_metrics`, `illumination_uniformity`, `detect_fov`) and `retinaprep.dedupe`. If code is copied, say so in the file.

## Phases

**1. Data and protocol.** Check licences and terms. Count images, patients, labels and resolution groups. Remove duplicates. Make patient-level train, validation and locked test sets, and keep one or more resolution groups fully aside as the "new camera". Write `docs/PROTOCOL.md` with metrics, the promotion rule and the drift alert rule before training anything. Start with a subset if the full data is too large, and say how it was chosen.

**2. Two models.** First a scikit-learn model on simple features such as blur, brightness, contrast and visible area, tuned with patient-grouped cross-validation. Then a small PyTorch network that trains on my 4 GB GPU. Log every run to MLflow with the data hash, git commit and settings. Compare macro F1, sensitivity for Reject, and calibration, each with patient-level 95% intervals. If the simple model is as good, ship the simple model.

**3. Registry and service.** Register the model that meets the promotion rule. Serve it with FastAPI and ONNX Runtime in Docker. Return the grade, probabilities, model version and a request ID. Reject files that are not images or not fundus photos. Test that ONNX and the original model agree. Measure p95 latency and memory.

**4. Automated deployment.** GitHub Actions runs lint, types, tests and a minimum quality check, builds the image and deploys it to AWS. See the cost rules below. Prove one bad release is blocked and one real rollback works, with timestamps.

**5. Monitoring.** Log input features, predicted grade, confidence, latency and model version. Never log images or file names. Use Prometheus and Grafana locally in Docker Compose. Compare at least two drift measures, for example population stability index and the Kolmogorov-Smirnov test, on features and predictions. Replay normal traffic many times to measure the false alarm rate, then replay the unseen resolution group and record how many images it takes to raise an alert.

**6. Retraining.** A drift alert opens a retraining request that I approve. In real life new photos arrive without labels, so state this openly: we imitate a labelling step by revealing EyeQ labels for a limited number of new images. Test several label budgets. Promote the new model only if it passes the written rule on both the old and the new group. Report before and after.

**7. Finish.** Architecture diagram, results with intervals, cost per 1,000 predictions, runbook, limitations, evidence screenshots and a teardown record.

## Cloud and cost rules

- Do not create, change or delete any cloud resource without my explicit yes for that step. Ask me for a monthly limit in rupees first.
- Phases 1 to 3 need no cloud at all.
- Compare the options and their current prices before choosing. AWS App Runner is closed to new customers. I have used Terraform with ECR, ECS Fargate and a load balancer in my `consulting-rag-assistant` repo, and a load balancer costs money even when idle.
- Set a budget alert first, and write and test the teardown script before the first deployment.
- GitHub Actions signs in to AWS with OpenID Connect and short-lived credentials. No stored access keys. Give each role the least access it needs.
- Collect evidence, then tear everything down. The README says when it was live and that it is now off.

## Rules to fix in phase 1

| Item | What to write down |
|---|---|
| Promotion rule | Minimum gain, and the drop allowed on the old group |
| Safety metric | Lowest acceptable sensitivity for Reject |
| Alert rule | Measure, threshold, window size and the accepted false alarm rate |
| Rollback trigger | The signal that sends us back to the previous version |

## Definition of done

The repo shows one full, recorded cycle: train, register, deploy, detect drift, retrain, promote and roll back. Each step has evidence, and the README states how reliable the drift alert really was.
