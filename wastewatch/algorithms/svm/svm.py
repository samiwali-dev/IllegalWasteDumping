"""Optical Flow + SVM: training (fit/validation) and scoring.

Returns a score in [0, 1] with decision threshold 0.5: a logistic squash of the SVM margin
(margin 0 -> 0.5); it is a ranking score, not a calibrated probability. Model file: svm.joblib (this folder).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from wastewatch import config
from algorithms.common.features import flow_features
from algorithms.common.metrics import binary_metrics, selection_key

SVM_PATH = Path(__file__).resolve().parent / "svm.joblib"

SVM_CANDIDATES = [dict(kernel="linear", C=0.01), dict(kernel="linear", C=0.1), dict(kernel="linear", C=1.0),
                  dict(kernel="rbf", C=0.1, gamma="scale"), dict(kernel="rbf", C=1.0, gamma="scale"),
                  dict(kernel="rbf", C=10.0, gamma="scale")]


def train_svm(x_fit, y_fit, x_val, y_val) -> dict:
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    results, best = [], None
    for params in SVM_CANDIDATES:
        model = Pipeline([("scale", StandardScaler()), ("svm", SVC(**params))]).fit(x_fit, y_fit)
        scores = _squash(model.decision_function(x_val))
        m = binary_metrics(y_val, scores)
        results.append(dict(params=params, validation=m))
        if best is None or selection_key(m) > selection_key(best[2]):
            best = (model, params, m, scores)
    joblib.dump(dict(model=best[0], params=best[1], features="flow_features_v1"), SVM_PATH, compress=3)
    return dict(params=best[1], validation=best[2], candidates=results, validation_scores=best[3].tolist())


def _squash(margin):
    return 1.0 / (1.0 + np.exp(-np.asarray(margin, dtype=float)))


_SVM = None


def svm_score(clip: np.ndarray) -> float:
    global _SVM
    if _SVM is None:
        _SVM = joblib.load(SVM_PATH)["model"]
    return float(_squash(_SVM.decision_function(flow_features(clip).reshape(1, -1)))[0])
