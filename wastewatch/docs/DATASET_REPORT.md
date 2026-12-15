# Dataset report

Numbers from `GET /api/datasets` (`training_jobs.dataset_overview()`), 2026-12-06.

## MIVIA-IWDD (video, dumping vs normal)
| Split | Videos | Dumping | Normal | Duration min / median / max | Total | Event time labelled |
|---|---:|---:|---:|---|---:|---:|
| Fit (training) | 320 | 160 | 160 | 4.0 / 19.0 / 109.5 s | 122.2 min | 160 |
| Validation | 80 | 40 | 40 | 2.9 / 17.8 / 69.5 s | 32.9 min | 40 |
| Official test | 100 | — | — | — | — | labels never read by development code |

- Split rule: stratified by label, seed 42, by video (no frame of one video in two splits). Same split as v1–v3.
- Frame rates (fit): 30 fps × 161, 25 × 91, 15 × 18, 24 × 15, 10 × 8.
- Annotations: a binary label plus one timestamp per dumping video. There are **no object boxes**, no action sub-classes (throw / drop / place / pick up / proper disposal) and no bin annotations.

## Object labels for the locator (`datasets/labels_v4`)
0 of 200 dumping videos are labelled. The labelling page (`/label/`, reviewer role, signed in through the platform) records the release moment and a box around the object, and optionally the start and end of the whole act and its kind (littering or dumping). Start and end let a model learn when an act begins and ends instead of one moment; the kind gives the littering/dumping rule something to be measured against. Until labels exist the locator cannot be trained or measured.

## ABODA (outside test set, `datasets/external/aboda`)
- 11 surveillance videos (30 fps, 640x480 or 720x480, 39 to 225 s) in which a person leaves a bag or other item behind: indoor, outdoor, night, strong lighting changes and one crowded hall. Source: https://github.com/kevinlin311tw/ABODA, downloaded 2026-12-06 (264 MB). `SOURCE.md` in the folder records the hashes.
- No license file in the repository: research use only, not redistributed. No labels are shipped.
- **Test only.** It has never been used to choose a threshold or a weight. Labels made on the labelling page go to `datasets/labels_external/aboda/` (one JSON per video: `abandoned`, `objects` = one entry per item with `release_time`, `box`, `visible`, optional `action_start` / `action_end`; the top-level fields copy the first item). The 11 labels made on 2026-12-06 hold one item each.
- It tests "an object is left behind and its owner walks away", which is close to dumping but not the same act (bags, not waste). Results show how the drop rule and the box transfer to new cameras, not dumping accuracy.
- The labelling page plays WebM copies in `datasets/v4_cache/external_web/`. They have the same frame rate and frame count, so times match (checked at 58 s in video1).

## TACO (images, waste objects)
1495 images were used (5 failed to load): 1271 for training and 224 for validation, split by near-duplicate groups. There are 22 catalogue classes.
Training boxes per class: litter 741, cigarette 552, plastic bag 438, can 352, food wrapper 316, bottle cap 305, plastic bottle 281, glass bottle 225, cardboard 204, straw 138, foam container 125, paper 107, plastic cup 84, paper cup 58, plastic container 49, plastic cutlery 33, tissue 32, garbage bag 28, food 7, medicine 7, sandal 6, battery 2.

TACO photos are close-ups, unlike surveillance views. Classes with fewer than about 50 boxes are unreliable.

## Gaps (cannot be trained or measured today)
- Littering-specific action classes in MIVIA.
- Object boxes / tracks for the dumped object (needed for "where").
- Bin fullness / overflow images.
- Footage from Makkah, Hajj or Umrah crowds.
- Labelled live-camera footage for alert precision.

## Data handling
- No dataset was downloaded in this work.
- Uploaded videos are deleted after analysis unless `privacy.keep_uploaded_videos` is on.
- Reviewer decisions are exported by `GET /api/feedback/verified` (admin) for a human-audited dataset update. They are **never** used for automatic retraining.
