"""Train the release-locator scorer on the user's labels (fit videos) and measure it (validation videos).

For every labelled video the locator's object tracks are built exactly as at run time
(analysis window around the window model's peak, NOT around the labelled time). A track
is a positive if, at or after the labelled release time, its box hits the labelled box
(IoU >= 0.3, or either box's centre inside the other). A logistic model on the track
features is trained on fit; validation reports:
  hit@1        best track hits the labelled object
  hit@3        one of the top three does
  time error   |predicted release time - labelled release time|
Usage: python wastewatch/training/train_locator.py [--rebuild]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config, labels, protocol
from algorithms.locator import locator as L
from algorithms.common.geometry import centre_inside, iou
from algorithms.common import clips as C
from algorithms.movinet import movinet as M

CACHE = config.DATASETS / "v4_cache" / "locator"


def peak_time(video) -> float:
    frames, times = C.cached_windows(video)
    centres, scores = M.scan_windows(frames, times)
    return float(centres[int(np.argmax(scores))])


def candidates(video, rebuild=False) -> dict:
    """Tracks with features and source-pixel boxes per sighting (cached per video)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{video.stem}.pkl"
    if path.is_file() and not rebuild:
        return pickle.loads(path.read_bytes())
    peak = peak_time(video)
    scene = L.build_scene(video.path, around=peak)
    rows = []
    for tr in scene.tracks:
        if len(tr.obs) < 3:
            continue
        f = L.track_features(scene, tr, peak)
        release, evidence, _ = L.release_and_evidence(scene, tr)
        rows.append(dict(features=f, release_time=release, evidence_time=evidence,
                         obs=[(o.t, [v / scene.scale for v in o.box]) for o in tr.obs]))
    data = dict(video_id=video.video_id, peak=peak, tracks=rows)
    path.write_bytes(pickle.dumps(data))
    return data


def _boxed(label: dict) -> list[dict]:
    """Visible labelled items (a video may hold several; older labels hold one)."""
    return [o for o in labels.objects(label) if o["visible"] and o["box"] is not None]


def hits(track: dict, label: dict) -> bool:
    """The track is one of the labelled items: seen at or after its release, overlapping its box."""
    for item in _boxed(label):
        box = item["box"]
        for t, b in track["obs"]:
            if t + 0.25 >= item["release_time"] and (iou(b, box) >= 0.3 or centre_inside(b, box) or centre_inside(box, b)):
                return True
    return False


def table(entries):
    x, y, groups = [], [], []
    for g, (data, label) in enumerate(entries):
        for tr in data["tracks"]:
            x.append([tr["features"][k] for k in L.FEATURES])
            y.append(int(hits(tr, label)))
            groups.append(g)
    return np.asarray(x, np.float32), np.asarray(y), np.asarray(groups)


def evaluate(entries, weights) -> dict:
    top1, top3, terr, no_candidate = [], [], [], 0
    for data, label in entries:
        if not data["tracks"]:
            no_candidate += 1
            top1.append(False); top3.append(False)
            continue
        ranked = sorted(data["tracks"], key=lambda tr: -L.score(tr["features"], weights))
        top1.append(hits(ranked[0], label))
        top3.append(any(hits(tr, label) for tr in ranked[:3]))
        terr.append(min(abs(ranked[0]["release_time"] - o["release_time"]) for o in labels.objects(label)))
    n = len(entries)
    return dict(videos=n, hit_at_1=round(float(np.mean(top1)), 3) if n else None,
                hit_at_3=round(float(np.mean(top3)), 3) if n else None, no_candidate=no_candidate,
                time_error_median_s=round(float(np.median(terr)), 2) if terr else None,
                time_within_1s=round(float(np.mean(np.array(terr) <= 1)), 3) if terr else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    def entries(split):
        out = []
        for vid, label in labels.all_labels(split).items():
            if not _boxed(label):
                continue
            video = protocol.require(vid, split)
            out.append((candidates(video, args.rebuild), label))
            print(split, vid, len(out[-1][0]["tracks"]), "tracks", flush=True)
        return out

    fit, val = entries("fit"), entries("validation")
    report = dict(protocol="trained on labelled fit videos, measured on labelled validation videos; test unused",
                  labelled=dict(fit=len(fit), validation=len(val)),
                  default_weights_validation=evaluate(val, L.DEFAULT_WEIGHTS))
    x, y, groups = table(fit)
    if len(fit) >= 20 and y.sum() >= 10:
        best = None
        for c in (0.03, 0.1, 0.3, 1.0, 3.0):
            folds = GroupKFold(n_splits=5)
            fold_scores = []
            for tr_idx, te_idx in folds.split(x, y, groups):
                model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000).fit(x[tr_idx], y[tr_idx])
                w = dict(bias=float(model.intercept_[0]), **{k: float(v) for k, v in zip(L.FEATURES, model.coef_[0])})
                te_groups = sorted(set(groups[te_idx]))
                fold_scores.append(evaluate([fit[g] for g in te_groups], w)["hit_at_1"])
            score = float(np.mean(fold_scores))
            if best is None or score > best[0]:
                best = (score, c)
        model = LogisticRegression(C=best[1], class_weight="balanced", max_iter=2000).fit(x, y)
        weights = dict(bias=float(model.intercept_[0]), **{k: float(v) for k, v in zip(L.FEATURES, model.coef_[0])})
        L.MODEL_PATH.write_text(json.dumps(dict(weights=weights, C=best[1], cv_hit_at_1=best[0],
                                                trained_on=f"{len(fit)} labelled fit videos"), indent=1) + "\n")
        report.update(trained_weights=weights, C=best[1], fit_cv_hit_at_1=round(best[0], 3),
                      trained_validation=evaluate(val, weights))
    else:
        report["note"] = "Not enough labelled fit videos yet (need >= 20 with visible objects); default weights kept."
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "locator.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "trained_weights"}, indent=1))


if __name__ == "__main__":
    main()
