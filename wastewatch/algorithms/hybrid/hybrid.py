"""From a window-score timeline to separate event proposals, and the hybrid decision per event.

Segmentation (hysteresis): a segment opens when the window probability reaches `on`, and closes
when it falls below `off` (< on), so one noisy window does not split one action into two events.
Segments closer than `merge_gap` seconds are merged (one action seen by overlapping windows is one
event; this is the deduplication step). Each segment keeps its start, end, peak time and the mean
of its two strongest windows (the same "top-2" statistic the window model was validated with).

Hybrid decision: a logistic stacker (artifacts/hybrid_stacker.json, trained on validation scores)
turns the four model scores into one calibrated probability. For an event the window input is the
event's own top-2 score; the three whole-video models describe the video as a whole.
"""
from __future__ import annotations

from pathlib import Path

import json
import math

import numpy as np

from wastewatch import config

STACKER_PATH = Path(__file__).resolve().parent / "hybrid_stacker.json"
FUSION_PATH = Path(__file__).resolve().parent / "fusion.json"            # validated averaging rule (fallback)
DEFAULT_FUSION = dict(weights={"movinet_window": 1, "movinet_clip": 1}, threshold=0.7)
FEATURE_ORDER = ("svm", "mlp", "movinet_clip", "movinet_window")


def segment(times, scores, on: float = 0.35, off: float | None = None, merge_gap: float = 1.5,
            pad: float = 1.5) -> list[dict]:
    times = np.asarray(times, dtype=float)
    scores = np.asarray(scores, dtype=float)
    off = on * 0.75 if off is None else off
    raw, start = [], None
    for i, s in enumerate(scores):
        if start is None and s >= on:
            start = i
        elif start is not None and s < off:
            raw.append((start, i - 1)); start = None
    if start is not None:
        raw.append((start, len(scores) - 1))
    merged = []
    for a, b in raw:
        if merged and times[a] - times[merged[-1][1]] <= merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    out = []
    for a, b in merged:
        seg = scores[a:b + 1]
        k = a + int(np.argmax(seg))
        top = np.sort(seg)[::-1][:2]
        out.append(dict(start=round(max(0.0, float(times[a]) - pad), 2), end=round(float(times[b]) + pad, 2),
                        peak_time=round(float(times[k]), 2), peak_score=round(float(scores[k]), 4),
                        window_score=round(float(top.mean()), 4), windows=int(b - a + 1)))
    return out


def fusion_rule() -> dict:
    """The averaging rule chosen on validation (training/train_whether.py), used when the stacker is missing."""
    return json.loads(FUSION_PATH.read_text(encoding="utf-8")) if FUSION_PATH.is_file() else DEFAULT_FUSION


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def stacker() -> dict | None:
    return json.loads(STACKER_PATH.read_text(encoding="utf-8")) if STACKER_PATH.is_file() else None


def hybrid_probability(scores: dict, model: dict | None = None) -> tuple[float, str]:
    """Calibrated probability from the available model scores. Falls back to the validated
    averaging rule (artifacts/fusion.json) when the stacker or one of its inputs is missing."""
    model = model if model is not None else stacker()
    if model and all(k in scores for k in model["features"]):
        z = model["bias"] + sum(w * _logit(scores[k]) for k, w in zip(model["features"], model["weights"]))
        return 1 / (1 + math.exp(-z)), "stacker"
    rule = fusion_rule()
    usable = {k: w for k, w in rule["weights"].items() if k in scores}
    if not usable:
        return float(scores.get("movinet_window", 0.0)), "window_only"
    return sum(w * scores[k] for k, w in usable.items()) / sum(usable.values()), "average"


def verdict(probability: float, threshold: float, margin: float, interpretation: str) -> str:
    """littering_candidate | uncertain | dismissed. Never more certain than the evidence allows:
    an object that was retrieved or was already there is not a littering candidate."""
    if probability < threshold - margin:
        return "dismissed"
    if interpretation in ("object_retrieved", "pre_existing"):
        return "dismissed" if probability < threshold + margin else "uncertain"
    if probability >= threshold + margin and interpretation == "left_behind":
        return "littering_candidate"
    return "uncertain"
