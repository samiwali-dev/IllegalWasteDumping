"""Shared classification metrics and the selection rule used by every model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def binary_metrics(y_true, scores, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    p = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    out = dict(threshold=threshold, accuracy=round(float(accuracy_score(y, p)), 4),
               macro_f1=round(float(f1_score(y, p, average="macro", zero_division=0)), 4),
               precision=round(float(precision_score(y, p, zero_division=0)), 4),
               recall=round(float(recall_score(y, p, zero_division=0)), 4),
               tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    out["auc"] = round(float(roc_auc_score(y, s)), 4) if len(set(y)) == 2 else None
    return out


def selection_key(m: dict) -> tuple:
    """Higher is better: macro F1, then fewer false alarms, then AUC."""
    return (m["macro_f1"], -m["fp"], m["auc"] or 0.0)


def save_report(name: str, report: dict) -> Path:
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS / f"{name}.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return path
