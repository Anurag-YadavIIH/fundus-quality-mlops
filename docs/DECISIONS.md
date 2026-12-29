# Decisions

One row per decision. "Agreed" means Anurag said yes or wrote it in the brief. "Proposed" means it is waiting for a yes. Anything decided after seeing results is marked "post hoc".

## Agreed

| Date (UTC) | Decision | Options considered | Reason |
|---|---|---|---|
| 2026-12-23 | Use EyeQ labels with EyePACS photos. Research use only, no product. | Not recorded. Set in the brief. | EyeQ gives a non-commercial licence. |
| 2026-12-23 | Split by patient, and remove duplicates first. | Random split; patient split only. | Two eyes share a patient. The same photo can also appear under two patient IDs, which a patient split misses. |
| 2026-12-23 | Say "resolution group", never "camera". | Treat resolution as the camera. | Resolution is only a stand-in for camera or site. |
| 2026-12-23 | Ship the simple model if it is as good as the network. | Always ship the network. | Cheaper to run and easier to explain. |
| 2026-12-23 | Phases 1 to 3 use no cloud. | Cloud from the start. | No need, and no cost. |

## Agreed with the phase 1 plan

| Date (UTC) | Decision | Options considered | Reason |
|---|---|---|---|
| 2026-12-23 | Start with the EyeQ official training part only: 12,543 images, 8,614 patients. | All 28,792 images; a random sample. | Its photos all come from the EyePACS training part, which should already be on the D drive. The other 16,249 need the EyePACS test part, noted in the audit repo as about 50 GB more. |
| 2026-12-23 | Prepare photos again from the originals. Do not reuse `preprocessed_512`. | Reuse the 512 px copies from the audit project. | Those copies were squashed to a square without keeping the aspect ratio. The amount of squash depends on the original size, so it can leak the resolution group. |
| 2026-12-23 | Keep a separate gate set for promotion decisions. | Use the locked test set for each promotion. | The promotion rule runs more than once. The locked test set may be opened only once. |
| 2026-12-23 | Python 3.12. | 3.11; 3.13. | PyPI has torch 2.3.1 wheels for Python 3.8 to 3.12 and none for 3.13. |
| 2026-12-23 | The rule numbers in `docs/PROTOCOL.md`. | Set them after seeing results. | Approved before any training. |
| 2026-12-23 | Protocol details added after the plan: Brier score and expected calibration error, 2,000 bootstrap samples, `old_validation` as the drift reference, no KS on the predicted grade, duplicate cut-off of 0.40. | Leave them open until phase 2 or 5. | Approved separately, before any training or real photo. |

## Agreed with the phase 2 plan

| Date (UTC) | Decision | Options considered | Reason |
|---|---|---|---|
| 2026-12-26 | Aim for 0.90 Reject sensitivity on validation, to pass the 0.85 floor on the gate. | Aim for exactly 0.85; take the most likely grade. | Chance alone moves the gate score by about 3 points. |
| 2026-12-26 | One network, ResNet-18 with ImageNet weights. | Several networks; training from zero. | It should fit in 4 GB, and the network is not the point of the project. |
| 2026-12-26 | Do not blur, brighten or crop photos during training. | The usual heavy changes. | They would change the true grade. |
| 2026-12-26 | `torch` 2.14.1 with CUDA 12.6, and 2.3.1 with CUDA 12.1 as the fallback. | The newest version. | 2.14 is the last version with a ready build for the GTX 1050. |
| 2026-12-26 | Add the linked patient unit to `sets.csv`. | Work it out again from the pairs file. | The pairs file is not in the repo and takes about half an hour to make. |
| 2026-12-26 | MLflow on the laptop only, with its usage data switched off. | A server; plain files. | One person uses it. SQLite is its default store. |

## Agreed with the phase 3 plan and after it

| Date (UTC) | Decision | Options considered | Reason |
|---|---|---|---|
| 2026-12-27 | Keep the model in a mounted folder, outside the Docker image. | Put it in the image. | The photo terms do not mention sharing weights. A rollback changes only the folder. |
| 2026-12-27 | Anurag asked for all remaining phases to be done without a stop at each plan. | One yes for each plan, as before. | Each plan and its rules are still written and committed before results are seen. Cloud steps, the locked test and going public still need their own yes. |

## Made while building phase 3

| Date (UTC) | Decision | Options considered | Reason |
|---|---|---|---|
| 2026-12-27 | Tell a retina from other pictures by its dark corners, its area and its colour. | Share of the lit part outside a circle; a trained model. | Ordinary pictures fill their corners. The circle test missed wide pictures. The limits refuse 5 of 4,368 `old_train` photos. |
| 2026-12-27 | Give Docker 2 GB, above the 1 GB target. | A limit of 1 GB. | A limit at the target would force the number instead of measuring it. |

## Made while building phases 4 to 6

| Date (UTC) | Decision | Options considered | Reason |
|---|---|---|---|
| 2026-12-27 | AWS stays free. The budget alert writes at the first cent of use, counted before credits. Set by Anurag. | A limit of 500 rupees a month. | The free plan charges nothing, but it ends in mid January 2027. |
| 2026-12-27 | The model file may be kept in a private bucket and image store in Anurag's own AWS account. Agreed by Anurag. | Keep the weights on the laptop only. | The service cannot run on AWS without them. No photo goes there. |
| 2026-12-27 | Remove everything and create it again before the first release. | Trust the script until the end. | A teardown that has never run is a guess. All 11 items went, and a separate check found nothing left. |
| 2026-12-27 | Set up AWS with a short sign-in of the account owner. | A separate admin user. | No key is stored, and nothing more is left behind. The owner can do everything, so the release itself uses a role that can touch only this service. |
| 2026-12-27 | Leave the drift thresholds as they are after the miss. | Raise them until the false alarms fit. | The rule was written first. Raising them now would only fit them to the test photos. |
| 2026-12-27 | A release also checks the Reject cut-off and the drift limits, not only the model file. Found in the review before the first release. | Check the model file only. | The cut-off decides how many Reject photos are caught. A changed one would have passed unseen. |
| 2026-12-27 | A live check that cannot finish counts as failed, and the release rolls back. Found in the same review. | Stop with an error. | Stopping there would leave an unchecked release live. |
| 2026-12-28 | The code is under the MIT licence and the repository becomes public. Agreed by Anurag. | Keep it private; no licence. | The Kaggle rules count public code as MIT. The photos, grades and models are not in it. |
| 2026-12-29 | The service does not start if a drift limit is missing or is not a number. | Pair signals with limits and ignore what is left over, as before. | A signal without a limit can never raise an alert, and nobody would notice. The limits of versions 2 and 3 are complete, so no result changes. |

## Made while building phase 2

Choices inside the approved plan, made before any real photo was used for training.

| Date (UTC) | Decision | Options considered | Reason |
|---|---|---|---|
| 2026-12-26 | Make training batches with threads. | PyTorch's own loader. | On Windows its workers are extra processes, and the laptop has little free memory. |
| 2026-12-26 | A photo's changes depend only on the seed, the epoch and its place. | One random stream. | A stopped run continues exactly as if it never stopped. |
| 2026-12-26 | Boosted trees do not stop early. | Early stopping, the usual choice. | It would hold out random photos and split patients. |

## Made while building phase 1

Choices inside the approved plan. Anurag can still change them, because no real photo has been processed.

| Date (UTC) | Decision | Options considered | Reason |
|---|---|---|---|
| 2026-12-23 | Compare local contrast to find duplicates. | Perceptual hash plus pixel difference, as in the audit repo; network embeddings. | The audit repo found no clear gap between true and false pairs, because colour changes count as difference. Embeddings need torch, which phase 1 does not. Cost: turned copies and very dark photos can be missed. |
| 2026-12-23 | Remove duplicates only where every photo in a cluster matches every other. Keep looser links together in one set. | Union-find clusters, as in the audit repo. | Long chains joined thousands of photos there. A leftover match still cannot cross two sets. |
| 2026-12-23 | Group sizes around the most common size, within 100 px. | Exact size; DBSCAN, as in the audit repo. | Exact size splits near twins, so a "new" group could have a twin in training. DBSCAN can chain. |
| 2026-12-23 | Read each original once: record size and hash, then prepare. | Two passes, as the plan drew it. | Half the disk reading. The original size is still recorded before resizing. |
| 2026-12-23 | Stop if over 1% of photos are unusable, or one linked unit holds over 2%. | Print a warning. | Either means something is wrong, and a person should look. |
| 2026-12-23 | Do not commit EyeQ grades. | Commit them with the ID list. | The code can download them. It avoids passing on licensed data. |
| 2026-12-23 | CI runs on Linux and Windows. | Linux only. | The real run is on a Windows laptop. |
| 2026-12-24 | A second run on the same work folder stops with an error. | Retry the failed write. | Two runs at once made both fail on Windows. A retry would hide the clash. |
| 2026-12-24 | Make each detailed map once and keep it on disk during the pairs step. Replaced on 2026-12-25. | Leave the code and wait a few hours; several processes. | Maps were made again for almost every pair. Scores were identical on 400 real photos. The laptop has little free memory for more processes. |
| 2026-12-25 | Decide duplicates by counting details that line up. Post hoc for the pairs, before any set or training. Agreed. | Move the 0.40 cut-off; also limit how many matches one photo may have. | Real copies scored as low as 0.40 and different photos as high as 0.79, so no single cut-off works. See `docs/PROTOCOL.md`. |
| 2026-12-25 | Pick candidate pairs with a screen that allows for a shift, and check the other eyes of matched patients. Post hoc for the pairs, before any set or training. Agreed. | Lower the old floor to 0.25 and list the gap as a limit. | The old screen never picked 7 shifted copies, at any useful floor. The new one keeps 5 partners per photo, so it needs no score cut-off. |
| 2026-12-26 | Count each detail once, and reject a zoom outside one half to double. Bug fix after seeing real pairs, before any set or training. | Only reject the zoom; ask a person to judge the false matches. | The count could shrink a photo to a dot and call it a match. Using each detail once removes the cause. The zoom limit guards against the rest. |
| 2026-12-25 | Keep each photo's details in a temporary file, and match them with a matrix product. | Work the details out again for each pair; OpenCV's matcher. | Each photo is read once. The distances are whole numbers, so the matrix product is exact. |
