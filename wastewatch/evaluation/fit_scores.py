"""Scores of the saved models on the 320 fit (training) videos, for the Models page.

Report-only: no model is trained or changed. The models learned from these same videos, so these numbers
show how well each model fits its training data (an upper bound), not how well it generalises; validation
and the one-time test show that. Same scoring path as evaluation/final_test.py.
Output: wastewatch/reports/fit_scores.json
Usage: python wastewatch/evaluation/fit_scores.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config, protocol
from algorithms.svm import svm as SVM
from algorithms.mlp import mlp as MLP
from algorithms.common import clips as C
from algorithms.movinet import movinet as M
from algorithms.common.metrics import binary_metrics
from algorithms.hybrid.hybrid import fusion_rule

REPORT = config.REPORTS / "fit_scores.json"
MODELS = ("svm", "mlp", "movinet_clip", "movinet_window")


def main():
    videos = protocol.fit_videos()
    rule = fusion_rule()
    rows, start = [], time.time()
    for i, v in enumerate(videos, 1):
        clip = C.load_clip(v.path)
        frames, times = C.decode_windows(v.path)
        _, ws = M.scan_windows(frames, times)
        s = dict(svm=SVM.svm_score(clip), mlp=MLP.mlp_score(clip), movinet_clip=M.clip_score(clip),
                 movinet_window=M.video_score(ws))
        fused = sum(w * s[k] for k, w in rule["weights"].items()) / sum(rule["weights"].values())
        rows.append(dict(video=v.video_id, label=v.label, fused=float(fused), **{k: float(x) for k, x in s.items()}))
        print(f"{i}/{len(videos)} ({time.time() - start:.0f}s)", flush=True)
    y = [r["label"] for r in rows]
    report = dict(note="Saved models scored on the fit (training) videos they learned from; report-only, nothing retrained. "
                       "Expect these to be higher than validation and test.",
                  split=f"fit: {len(rows)} videos from the official training set",
                  fusion_rule=rule, decision=binary_metrics(y, [r["fused"] for r in rows], rule["threshold"]),
                  models={k: binary_metrics(y, [r[k] for r in rows]) for k in MODELS},
                  videos=rows)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    REPORT.write_bytes((json.dumps(report, indent=1) + "\n").encode("utf-8"))
    print(json.dumps({k: v for k, v in report.items() if k != "videos"}, indent=1))


if __name__ == "__main__":
    main()
