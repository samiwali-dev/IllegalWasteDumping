# Model evaluation

All v4 numbers come from files in `wastewatch/reports/`; the historical v3 test result comes from `results/detection_v3/final_test_report.json` (also served by `GET /api/evaluation` and shown on the
Models page). Validation = 80 MIVIA-IWDD videos (40 dumping / 40 normal) from the official training set. These
same videos were used for model selection, so validation numbers are **optimistic**. The official test set was
not used for anything in this work.

## Video classification (per video, threshold 0.5)
| Model | Accuracy | Precision | Recall | Macro-F1 | AUC | Source |
|---|---:|---:|---:|---:|---:|---|
| Optical flow + SVM | 0.663 | 0.628 | 0.800 | 0.656 | 0.700 | `reports/svm.json` |
| Motion features + MLP | 0.763 | 0.723 | 0.850 | 0.761 | 0.723 | `reports/mlp.json` |
| MoViNet-A0, whole video | 0.850 | 0.850 | 0.850 | 0.850 | 0.883 | `reports/movinet_clip.json` |
| MoViNet-A0, 3 s windows (top-2 mean) | 0.825 | 0.842 | 0.800 | 0.825 | 0.871 | `reports/movinet_window.json` |
| **Hybrid logistic stacker (LOO)** | 0.850 | 0.850 | 0.850 | **0.850** | **0.888** | `reports/hybrid.json` |

Fusion comparison (`reports/hybrid.json`):
| Method | Macro-F1 | AUC | Note |
|---|---:|---:|---|
| Stacker, 10-fold CV | 0.850 | 0.896 | Selected (C = 0.1 by LOO) |
| Averaging rule, nested 10-fold CV | 0.837 | 0.838 | Honest estimate of the old rule |
| Averaging rule, in-sample | 0.875 | 0.898 | The old headline: optimistic, chosen and measured on the same videos |

Stacker weights on logits: SVM 0.186, MLP 0.114, MoViNet clip 0.170, MoViNet window 0.120, bias −0.105.

## When: temporal localisation and scan modes (`reports/benchmark_modes.json`)
This uses the window model alone on the 80 validation videos. "Time error" is the distance between the strongest window centre and the annotated event time, measured over 38 dumping videos whose annotation falls inside the video.

| Mode | Hop | AUC | Macro-F1 | Median time error | Within 2 s | Windows/video | Frames in a window | s/video | × real time | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fast | 1 s | 0.887 | 0.787 | 2.0 s | 50% | 23.1 | 32% | 1.55 | 16.0 | 1249 MB |
| Balanced (default) | 0.5 s | 0.871 | 0.825 | 2.5 s | 50% | 44.8 | 32% | 1.71 | 14.4 | 1260 MB |
| High temporal accuracy | 0.125 s (4 phases) | 0.863 | 0.749 | 2.33 s | 50% | 334.9 | 98.5% | 6.47 | 3.8 | 1270 MB |

Findings:
- **Balanced has the best F1.** High mode covers almost every frame, but its F1 drops to 0.749: with seven times more windows, the top-2 mean finds more high-scoring windows on normal videos (12 false positives against 6). Its recall equals Balanced (0.80). The threshold was tuned on Balanced-like sampling. High mode is offered for re-checking specific videos, and the UI says this.
- Peak memory is flat across modes (about 1.25 GB process RSS), so streaming decode keeps memory bounded regardless of video length.
- "Frames in a window" is 32% in Fast and Balanced because windows sample 8 fps from 25–30 fps video. The whole timeline is still covered in time: every 0.125 s sample belongs to some window. High mode adds phase-shifted passes so that every decoded frame is used.

## What: waste detector (`reports/waste_yolo.json`)
YOLOv8s trained on TACO with 22 catalogue classes, measured on the TACO validation split (224 images): **mAP50 0.294**, mAP50-95 0.242, precision 0.426, recall 0.313. Small items are weak: per-class mAP50-95 is 0.066 for cigarettes, 0.027 for litter and 0.0 for food. Items found only by YOLO-World prompts are **not evaluated**; the app adds "open vocabulary" next to such names in analyses, incidents, live alerts and photo sorting.

## Where: locator diagnostics (proxy only, `evaluation/locator_diagnostics.py`)
There are still no object-box labels, so the locator's accuracy is **unknown**. To check a user report that it
picked distant things instead of what the person dropped, the locator was run on the 40 validation dumping videos
around their annotated time, and pictures of each choice were inspected (`reports/locator_diag_before|after/`).
Proxy measures, before and after the fix of 2026-12-06:

| Proxy (40 validation videos) | Before | After |
|---|---|---|
| Release time within 2 s of the annotated time | 50% | 60% |
| Median release time error | 2.0 s | 1.33 s |
| Chosen object within half a body height of a **person** (1.5 s before it appeared) | 22.5% | 32.5% |
| … of a vehicle | 65% | 57.5% |
| … of no detected actor | 12.5% | 10% |

- These are not accuracy figures: being close to a person or to the annotated time does not prove the box is the dropped object.
- After the review of 2026-12-06 (people detected at 1280 px from confidence 0.10, owners, moving figures; `reports/locator_diag_review/`): release within 2 s 60%, median error 1.74 s. The chosen object is within half a body height of a person in 42.5% of videos and of a vehicle in 40%. The owner is a person in 23 videos, a moving figure in 5, a vehicle in 11, and none in 1.
- When no actor was near the chosen object, it is labelled `no_actor_nearby` ("No person near the object") and never becomes a candidate on its own.

## Is the person seen? (`reports/person_detector_check.json`)
5 frames around the annotated time of each of the 40 validation dumping videos (200 frames), YOLOv8n COCO person class:

| Setting | Frames with a person | Videos with no person in any frame |
|---|---|---|
| 640 px, confidence 0.25 (used until 2026-12-06) | 59 / 200 | 20 / 40 |
| 1280 px, confidence 0.25 | 63 / 200 | 15 / 40 |
| 1280 px, confidence 0.10 (used now) | 95 / 200 | 9 / 40 |

Many MIVIA people are blurred by the dataset or sit inside vehicles. A visual check of the 143 boxes between 0.10 and 0.25 on validation frames showed mostly real people (seated, distant, cycling, blurred), plus some static false ones (a poster, lamp posts). A static "person" cannot walk away, so it cannot make a drop. No person-box labels exist, so detector precision is not measured.

## Drop rule as a detector on its own (`reports/drop_detector.json`)
"Watch the actors; an event whenever one leaves an object behind." This was run over whole validation videos without the window model:

Each candidate is saved with the value of every extra check, so rule variants are compared on the same candidates. Current person detection, 80 validation videos:

| Variant | Dumping videos with a drop | Non-dumping videos with a drop | Precision | Recall | F1 | Time error (median / within 2 s) |
|---|---|---|---|---|---|---|
| base | 30/40 | 22/40 | 0.577 | 0.75 | 0.652 | 1.45 s / 63% |
| base+late | 29/40 | 21/40 | 0.58 | 0.725 | 0.644 | 1.49 s / 66% |
| base+late+alone | 29/40 | 21/40 | 0.58 | 0.725 | 0.644 | 1.49 s / 62% |
| base+late+ghost | 25/40 | 18/40 | 0.581 | 0.625 | 0.602 | 1.97 s / 52% |
| base+late+shaky | 28/40 | 17/40 | 0.622 | 0.7 | 0.659 | 1.45 s / 64% |
| full | 24/40 | 15/40 | 0.615 | 0.6 | 0.608 | 1.79 s / 50% |

- `locator.is_drop` uses **base+late+alone**. "Alone" means seen on its own for 2 s, or until the clip ends if it ends sooner. The silhouette (`ghost`) and camera-shake (`shaky`) checks are measured but not used: across runs, each removed about as many real drops as false alarms. A first version of "alone" that always required 2 s cost 8 real drops, because MIVIA clips often end 1–2 s after the dumping (`reports/drop_detector_v2_strict_alone.json`).
- Earlier run, before people were detected at 1280 px / 0.10 (`reports/drop_detector_v1.json`, base rule): F1 0.667, median time error 3.0 s, 38.7% within 2 s. With better person detection, video-level detection stays about the same, but drops are timed much better (about 1.5 s median, over 60% within 2 s).
- Differences of one or two videos are noise at this size, and the variant was chosen on these same videos.
- With settled ends of drifting tracks as their own tracks (4.2.2, `reports/settled_split.json`): base+late+alone finds a drop in 31/40 dumping and 22/40 non-dumping videos (precision 0.585, recall 0.775, F1 0.667). Over the 40 dumping videos, the locator's release-time median error is 1.43 s, with 60% within 2 s. Ranking objects picked up again last then gives 57.5% within 2 s (`reports/settled_split_ranking.json`; see CHANGELOG 4.2.2 for why).
- The drop rule is weaker than the window/hybrid models (window F1 0.825, hybrid 0.85), so it is **not** used as a trigger. It explains the events those models raise.

## Not evaluated
| Component | Why |
|---|---|
| Release locator (where) | No object boxes labelled (`datasets/labels_v4` empty); runs on default weights. |
| Object tracking | No ground-truth tracks for MIVIA; MOTA/IDF1 would be invented. |
| Interpretation (left behind / retrieved / pre-existing) | Rule-based; no labels exist for these distinctions. |
| Littering vs dumping kind, owner type | Rule-based; no labels exist. |
| v4 hybrid on the official test set | The one-time run (`evaluation/final_test.py`) has not been executed. |
| Live alert precision/recall | No labelled live footage. |

## Historical (report only)
v3 detection on the official test set (one-time run, 100 videos): macro-F1 0.807, precision 0.919, recall 0.68, AUC 0.932, median time error 1.0 s. These are v3 models, and that test set had been viewed in earlier rounds, so the result is not a clean held-out estimate for v4.
