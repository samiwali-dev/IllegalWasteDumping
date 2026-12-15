"""Model reports for the dashboard, assembled only from saved evaluation files.

Every entry says which task it measures and on which data, so detection mAP is never placed next
to video-classification accuracy as if they were the same measurement. ROC / PR curves are computed
from the saved per-video validation scores and the validation labels. Missing results are returned
as status "not_evaluated" with the reason.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache

import numpy as np

from wastewatch import config, protocol

WHETHER = {
    "svm": dict(title="Optical Flow + SVM", family="Classical ML baseline",
                architecture="Farneback optical flow on 24 frames (112 px) -> 320 statistics (4 time bins x 4x4 grid x 5) -> "
                             "StandardScaler -> SVM (6 kernel/C candidates, chosen on validation)",
                strengths="Fast on CPU, interpretable features, little data needed",
                limitations="Only 24 frames over the whole video: short actions can fall between frames; global motion statistics "
                            "do not know which object moved; margin squashed by a logistic, not a calibrated probability"),
    "mlp": dict(title="Neural network (MLP)", family="Neural baseline",
                architecture="528 hand-crafted motion + scene-change features -> MLP (Linear-BatchNorm-GELU-Dropout blocks, "
                             "3 configurations, early stopping on validation macro-F1). It is a multilayer perceptron, not a CNN/RNN.",
                strengths="Learns non-linear combinations of motion features; small and fast",
                limitations="Same 24-frame sampling as the SVM; features fixed by hand; no per-epoch training history was saved"),
    "movinet_clip": dict(title="MoViNet-A0 (whole video)", family="Spatio-temporal deep learning",
                         architecture="MoViNet-A0 3D-CNN (Kinetics-600 pretrained, Atze00 PyTorch port @ c2d1edf), binary head, "
                                      "24 frames spread over the whole video, 112 px",
                         strengths="Learns appearance and motion jointly; best single whole-video model on validation",
                         limitations="Sees the whole video at ~1 frame per second for typical lengths; cannot say when"),
    "movinet_window": dict(title="MoViNet-A0 (3 s windows)", family="Temporal action localisation",
                           architecture="Same backbone fine-tuned on 3 s windows (24 frames at 8 fps, 172 px) around annotated events; "
                                        "slid over the full timeline; video score = mean of the top-2 windows",
                           strengths="Covers the whole timeline densely and gives WHEN",
                           limitations="Trained from one timestamp per video; MIVIA has no action classes beyond dumping / normal"),
    "hybrid": dict(title="Hybrid engine (stacker)", family="Fusion",
                   architecture="Logistic regression on the logits of the four model scores, trained on validation; "
                                "measured by leave-one-out and 10-fold cross-validation",
                   strengths="Calibrated probability; uses complementary models",
                   limitations="Trained and measured on the same 80 videos via cross-validation; the one-time official test "
                               "measured the averaging rule, not this stacker; "
                               "only 0.013 macro-F1 above the honest estimate of the old averaging rule"),
}


@lru_cache(maxsize=1)
def _labels():
    return {v.video_id: v.label for v in protocol.validation_videos()}


def _read(name):
    p = config.REPORTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def curves(ids, scores):
    from sklearn.metrics import precision_recall_curve, roc_curve
    lab = _labels()
    y = np.array([lab[i] for i in ids])
    s = np.asarray(scores, dtype=float)
    fpr, tpr, _ = roc_curve(y, s)
    prec, rec, _ = precision_recall_curve(y, s)
    return dict(roc=[[round(float(a), 4), round(float(b), 4)] for a, b in zip(fpr, tpr)],
                pr=[[round(float(r), 4), round(float(p), 4)] for r, p in zip(rec, prec)])


def _whether(name):
    meta = dict(WHETHER[name])
    rep = _read(name)
    if rep is None:
        return dict(meta, id=name, status="not_evaluated", reason="No saved report")
    if name == "hybrid":
        m = rep["stacker_loo"]
        extra = dict(comparison=dict(stacker_10fold=rep["stacker_10fold"], average_rule_nested=rep["average_rule_nested_10fold"],
                                     average_rule_in_sample=rep["average_rule_reported_in_sample"]))
    else:
        m = rep["validation"]
        extra = {}
    history = [dict(epoch=h["epoch"], train_loss=round(h["train_loss"], 4), val_macro_f1=h["validation"]["macro_f1"],
                    val_accuracy=h["validation"]["accuracy"], val_auc=h["validation"].get("auc"))
               for h in rep.get("history", [])]
    m = dict(m)
    m["fpr"] = round(m["fp"] / max(1, m["fp"] + m["tn"]), 4)
    m["fnr"] = round(m["fn"] / max(1, m["fn"] + m["tp"]), 4)
    return dict(meta, id=name, status="evaluated", task="Video classification: dumping vs normal (per video)",
                data="MIVIA-IWDD validation split: 80 videos (40 dumping / 40 normal) from the official training set",
                metrics=m, confusion=dict(tp=m["tp"], fp=m["fp"], fn=m["fn"], tn=m["tn"]),
                curves=curves(rep["validation_ids"], rep["validation_scores"]), history=history,
                selected=rep.get("params") or rep.get("model") or rep.get("hyper"), **extra)


def _waste_yolo():
    rep = _read("waste_yolo")
    if rep is None:
        return dict(id="waste_yolo", status="not_evaluated", reason="No saved report")
    hist = []
    path = config.V4_ROOT / "runs" / "waste_yolo" / "results.csv"
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row = {k.strip(): v for k, v in row.items()}
                hist.append(dict(epoch=int(row["epoch"]), train_box_loss=float(row["train/box_loss"]), train_cls_loss=float(row["train/cls_loss"]),
                                 val_box_loss=float(row["val/box_loss"]), val_cls_loss=float(row["val/cls_loss"]),
                                 map50=float(row["metrics/mAP50(B)"]), map50_95=float(row["metrics/mAP50-95(B)"])))
    return dict(id="waste_yolo", title="Waste detector (YOLOv8s on TACO)", family="Object detection", status="evaluated",
                task="Object detection: waste items by catalogue class (boxes)",
                data="TACO validation split, 224 images (near-duplicate-grouped split)",
                architecture="YOLOv8s (COCO-pretrained), 22 catalogue classes, 640 px, 120 epochs, cosine LR",
                metrics=dict(precision=rep["precision"], recall=rep["recall"], map50=rep["map50"], map50_95=rep["map50_95"],
                             train_minutes=rep["train_minutes"]),
                per_class=rep["map50_95_per_class"], history=hist,
                strengths="Names 22 waste categories and maps them to bins",
                limitations="mAP50 0.29: weak, especially for small items (cigarette 0.07 mAP50-95) and food (0.0). "
                            "TACO photos are close-ups, unlike surveillance views; 'battery' and 'medicine' have too few val boxes.")


def _legacy():
    out = []
    p = config.V4_ROOT / "reports" / "history" / "v3_final_test_report.json"   # kept from the removed v3 project
    if p.is_file():
        rep = json.loads(p.read_text(encoding="utf-8"))
        out.append(dict(id="v3_final_test", title="Detection v3 on the official test set (one-time run)", family="Historical",
                        status="evaluated", task="Video classification: dumping vs normal (per video)",
                        data="MIVIA-IWDD official test: 100 videos, run once, report-only",
                        metrics=dict(rep["detection_v3"], timing_median_error_s=rep["timing"]["median_error_s"],
                                     timing_within_2s=rep["timing"]["within_2s"]),
                        components=dict(movinet_alone=rep["movinet_alone"], window_model_alone=rep["window_model_alone"]),
                        limitations="v3 models (not the v4 retrains). The official test set had been looked at in earlier "
                                    "rounds (see README), so these numbers are exploratory, not a clean held-out estimate."))
    return out


def _not_evaluated():
    return [
        dict(id="locator", title="Release locator (WHERE)", status="not_evaluated",
             reason="No object boxes are labelled yet (datasets/labels_v4 is empty). Label videos at /label/, then run "
                    "training/train_locator.py to get hit@1 / hit@3 / time error."),
        dict(id="tracking", title="Object tracking", status="not_evaluated",
             reason="No ground-truth tracks exist for MIVIA; MOTA/IDF1 cannot be computed honestly."),
        dict(id="interpretation", title="Event interpretation (left behind / retrieved / pre-existing)", status="not_evaluated",
             reason="Rule-based; MIVIA has no labels for these distinctions."),
        dict(id="drops", title="Drop rule, owner type and littering / dumping kind", status="not_evaluated",
             reason="Rule-based (detect/locator.py). As a detector on its own it was only checked against video labels "
                    "(reports/drop_detector.json); owner and kind have no labels at all."),
    ] + ([] if _read("final_test") else [
        dict(id="v4_test", title="v4 on the official test set", status="not_evaluated",
             reason="The one-time report-only run (evaluation/final_test.py) has not been executed.")])


SPLIT_MODELS = ("svm", "mlp", "movinet_clip", "movinet_window")
KEEP = ("accuracy", "macro_f1", "precision", "recall", "auc", "tp", "fp", "fn", "tn")


def _pick(m):
    return {k: m.get(k) for k in KEEP} if m else None


def splits():
    """Each model's score on the fit (training), validation and official test videos, from saved reports only."""
    fit, test = _read("fit_scores"), _read("final_test")
    rule = (test or fit or {}).get("fusion_rule")
    rows = []
    for name in SPLIT_MODELS:
        rep = _read(name)
        rows.append(dict(id=name, title=WHETHER[name]["title"],
                         fit=_pick(fit["models"].get(name)) if fit else None,
                         validation=_pick(rep["validation"]) if rep else None,
                         test=_pick(test["models"].get(name)) if test else None))
    if rule:
        names = " + ".join(rule["weights"])
        rows.append(dict(id="decision", title=f"Final decision (average of {names})", final=True,
                         fit=_pick(fit["decision"]) if fit else None, validation=_pick(rule.get("validation")),
                         test=_pick(test["decision"]) if test else None))
    hyb = _read("hybrid")
    if hyb:
        rows.append(dict(id="hybrid", title=WHETHER["hybrid"]["title"], fit=None, validation=_pick(hyb["stacker_loo"]), test=None,
                         note="Trained on the validation videos (shown: leave-one-out); not part of the one-time test run."))
    return dict(
        rows=rows,
        columns=dict(
            fit=dict(n=len(fit["videos"]) if fit else None, available=bool(fit),
                     about="Videos the models learned from: shows fit, expected to be the highest (not generalisation)."),
            validation=dict(n=80, available=True, about="Held out from training but used to pick settings and thresholds."),
            test=dict(n=len(test["videos"]) if test else None, available=bool(test),
                      about="Official MIVIA test videos, run once after every setting was fixed; nothing changed afterwards.")),
        test_timing=test.get("timing") if test else None)


def all_reports() -> dict:
    whether = [_whether(n) for n in ("svm", "mlp", "movinet_clip", "movinet_window", "hybrid")]
    bench = _read("benchmark_modes")
    return dict(classification=whether, splits=splits(), detection=[_waste_yolo()], historical=_legacy(), not_evaluated=_not_evaluated(),
                benchmark=bench or dict(status="not_evaluated", reason="Run evaluation/benchmark_modes.py"),
                notes=["Classification metrics (per video) and detection metrics (mAP over boxes) measure different tasks and are shown separately.",
                       "All validation numbers come from the 80-video validation split that was also used for model selection; they are "
                       "optimistic estimates of performance on new videos."])
