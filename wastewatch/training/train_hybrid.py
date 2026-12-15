"""Train and evaluate the hybrid stacker on the 80 validation videos (official test unused).

Inputs: the four models' saved validation scores (reports/<model>.json, same video order).
Model:  logistic regression on the logits of the four scores (calibrated output probability).
Honest estimate: leave-one-out and 10-fold predictions for the stacker, and nested 10-fold for the
old "choose a weighted average + threshold on the same data" rule, so both are measured the same way.
Output: artifacts/hybrid_stacker.json, reports/hybrid.json
Usage:  python wastewatch/training/train_hybrid.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config, protocol
from algorithms.hybrid.hybrid import FEATURE_ORDER, STACKER_PATH
from algorithms.common.metrics import binary_metrics

AVERAGE_OPTIONS = [{"movinet_window": 1}, {"movinet_clip": 1}, {"movinet_window": 1, "movinet_clip": 1},
                   {"movinet_window": 2, "movinet_clip": 1}, {"movinet_window": 1, "movinet_clip": 2},
                   {"movinet_window": 1, "movinet_clip": 1, "mlp": 1},
                   {"movinet_window": 1, "movinet_clip": 1, "mlp": 1, "svm": 1}]


def logits(x):
    x = np.clip(x, 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold

    val = protocol.validation_videos()
    ids = [v.video_id for v in val]
    y = np.array([v.label for v in val])
    cols = []
    for name in FEATURE_ORDER:
        rep = json.loads((config.REPORTS / f"{name}.json").read_text(encoding="utf-8"))
        if rep["validation_ids"] != ids:
            raise ValueError(f"{name}: validation order differs")
        cols.append(np.asarray(rep["validation_scores"], dtype=float))
    X = np.stack(cols, 1)
    L = logits(X)

    def fit(xs, ys, c):
        return LogisticRegression(C=c, max_iter=2000).fit(xs, ys)

    # choose C by leave-one-out, then report the LOO predictions of that C (small optimism, stated)
    loo = {}
    for c in (0.1, 0.3, 1.0, 3.0):
        p = np.zeros(len(y))
        for tr, te in LeaveOneOut().split(L):
            p[te] = fit(L[tr], y[tr], c).predict_proba(L[te])[:, 1]
        loo[c] = p
    best_c = max(loo, key=lambda c: (binary_metrics(y, loo[c])["macro_f1"], binary_metrics(y, loo[c])["auc"]))
    skf = StratifiedKFold(10, shuffle=True, random_state=config.SEED)
    kfold_stack, nested_avg = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in skf.split(X, y):
        kfold_stack[te] = fit(L[tr], y[tr], best_c).predict_proba(L[te])[:, 1]
        best = None
        for w in AVERAGE_OPTIONS:
            idx = [FEATURE_ORDER.index(k) for k in w]
            s = (X[:, idx] * np.array(list(w.values()))).sum(1) / sum(w.values())
            for th in (0.3, 0.4, 0.5, 0.6, 0.7):
                f = f1_score(y[tr], s[tr] >= th, average="macro")
                if best is None or f > best[0]:
                    best = (f, s, th)
        nested_avg[te] = (best[1][te] >= best[2]).astype(float)

    final = fit(L, y, best_c)
    model = dict(features=list(FEATURE_ORDER), weights=[float(v) for v in final.coef_[0]], bias=float(final.intercept_[0]),
                 C=best_c, input="logit of each model's probability", trained_on="80 validation videos (official train); test unused")
    STACKER_PATH.write_text(json.dumps(model, indent=1) + "\n", encoding="utf-8")
    report = dict(
        protocol="80 validation videos; stacker measured by leave-one-out and 10-fold CV; test unused",
        model=model,
        stacker_loo=binary_metrics(y, loo[best_c]),
        stacker_10fold=binary_metrics(y, kfold_stack),
        average_rule_nested_10fold=binary_metrics(y, nested_avg),
        average_rule_reported_in_sample=json.loads((config.REPORTS / "fusion.json").read_text(encoding="utf-8"))["best"]["validation"],
        note="The averaging rule's in-sample score was chosen on the same 80 videos and is optimistic; "
             "compare the cross-validated rows.",
        validation_ids=ids, validation_scores=loo[best_c].tolist())
    (config.REPORTS / "hybrid.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("validation_ids", "validation_scores")}, indent=1))


if __name__ == "__main__":
    main()
