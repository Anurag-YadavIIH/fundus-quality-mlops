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

## Proposed, waiting for a yes

| Date (UTC) | Proposal | Options considered | Reason |
|---|---|---|---|
| 2026-12-23 | Start with the EyeQ official training part only: 12,543 images, 8,614 patients. | All 28,792 images; a random sample. | Its photos all come from the EyePACS training part, which should already be on the D drive. The other 16,249 need the EyePACS test part, noted in the audit repo as about 50 GB more. |
| 2026-12-23 | Prepare photos again from the originals. Do not reuse `preprocessed_512`. | Reuse the 512 px copies from the audit project. | Those copies were squashed to a square without keeping the aspect ratio. The amount of squash depends on the original size, so it can leak the resolution group. |
| 2026-12-23 | Keep a separate gate set for promotion decisions. | Use the locked test set for each promotion. | The promotion rule runs more than once. The locked test set may be opened only once. |
| 2026-12-23 | Python 3.12. | 3.11; 3.13. | PyPI has torch 2.3.1 wheels for Python 3.8 to 3.12 and none for 3.13. |
