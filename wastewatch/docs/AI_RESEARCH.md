# AI research notes

Why each technique was chosen, and the alternatives that were considered. References are standard
publications cited from the author's knowledge. They were not re-checked online in this session; verify
details before quoting them.

## Temporal action recognition: when did littering happen?
- **Chosen: MoViNet-A0** (Kondratyuk et al., "MoViNets: Mobile Video Networks for Efficient Video Recognition", CVPR 2021), transferred from Kinetics-600.
  - It is small (7 MB) and fast on an 8 GB GPU, which allows dense 3 s windows over whole videos at about 14× real time (measured, see MODEL_EVALUATION.md).
  - Two heads are used: one sees the whole video (24 frames at 112 px), and one scores sliding 3 s windows (24 frames at 8 fps, 172 px).
- **Classical baselines kept:**
  - Farnebäck dense optical flow (G. Farnebäck, "Two-Frame Motion Estimation Based on Polynomial Expansion", SCIA 2003) summarised on a 4×4 × 4-bin grid, with an RBF SVM;
  - a motion/scene-change MLP.
  - They are weaker (F1 0.66 / 0.76) but cheap, and they are interpretable for the AI Lab.
- **Considered, not adopted:**
  - Larger video transformers: they don't fit the 8 GB GPU at the window density needed, and 320 training videos are too few to fine-tune them.
  - Temporal action detection heads such as boundary regression: MIVIA has one timestamp per video and no start/end boundaries, so they cannot be trained honestly.

## Fusion
- **Chosen: logistic stacking** on model logits (stacked generalisation: D. Wolpert, "Stacked Generalization", Neural Networks 1992), with strong L2 regularisation (C = 0.1).
  - It is evaluated with leave-one-out and 10-fold CV on the validation scores.
  - It replaced a hand-picked averaging rule whose 0.875 F1 was in-sample (0.837 under nested CV).

## Event segmentation
Hysteresis thresholding over window scores: the on level is 0.35 and the off level is 0.75 × on. Spans closer than 1.5 s are merged and each span is padded by 1.5 s. This gives several events per video and does not cut a single action in two during a short dip in score. Proposals that the locator resolves to the same object (release within 3 s, IoU ≥ 0.4) are merged.

## Object detection and naming: what was dropped?
- **Chosen: YOLOv8s** (Ultralytics YOLOv8, 2023) fine-tuned on **TACO** (Proença & Simões, "TACO: Trash Annotations in Context for Litter Detection", arXiv 2003.06975, 2020), mapped to 22 catalogue classes and 4 bins.
- **Open vocabulary:** **YOLO-World** (Cheng et al., "YOLO-World: Real-Time Open-Vocabulary Object Detection", CVPR 2024) covers items TACO lacks (dates, jerrycans…). It is labelled "open vocabulary, not evaluated" in the app.
- Names below `waste.min_confidence` become "Unidentified object": a wrong name is worse than no name.

## Localisation: where is the object?
A rule-feature locator:
1. People and vehicles are removed from a background model, and new static regions and detector boxes are tracked.
2. The tracks are scored by 11 interpretable features (near an actor at birth, the actor leaves, the object stays static and persists, …). Nearness is measured in the actor's own height, so it is scale-aware: 20 px is touching for a person near the camera and far for a distant one. Vehicles count for at most 0.6 of a person.
3. A logistic scorer exists, but it needs labelled boxes, so default weights are used and the UI says so.

Person-centred drops: every object track gets an owner, the actor it appeared from. Actors are detected people and vehicles, plus "moving figures": regions travelling across the scene, often blurred or small people. A drop is an owned object that stays still while that owner walks away. Actor IDs are short-lived, built from overlap and position inside one clip, with no appearance model, so nobody is re-identified. A drop is classed as littering (a small item from a person) or dumping (bulky, several items, or from a vehicle) by rule.

Retrieval is flagged when the object disappears at least 2 s before the end of the span while an actor is near it.

## Privacy
- Head regions are pixelated from person boxes (YOLOv8n COCO, person class, 1280 px input, confidence from 0.10, so that small and distant people are found too; see MODEL_EVALUATION). This is the top ~22% of each person box, and it does not depend on detecting a face.
- Optional: **YuNet** (Wu et al., "YuNet: A Tiny Millisecond-level Face Detector", Machine Intelligence Research 2023) runs through OpenCV `FaceDetectorYN` if its ONNX weights are installed. They are not downloaded, because that needs approval.
- No face recognition, re-identification or cross-camera tracking is used. These are excluded by design, not just turned off.

## Explicitly not done
- No automatic penalties from predictions.
- No automatic retraining from reviewer feedback.
- No claims about Hajj deployment.
