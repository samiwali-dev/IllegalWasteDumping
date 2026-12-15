"""ONE-TIME, REPORT-ONLY evaluation of v4 on the 100 official test videos.

Everything is fixed before this runs. It writes wastewatch/reports/final_test.json and refuses to
run again unless --i-understand-this-is-a-second-look is given (a second look at test results
invites tuning on them). Nothing in the code or models may be changed because of these numbers.
Usage: python wastewatch/evaluation/final_test.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config, protocol
from algorithms.svm import svm as SVM
from algorithms.mlp import mlp as MLP
from algorithms.common.metrics import save_report
from algorithms.common import clips as C
from algorithms.movinet import movinet as M
from algorithms.common.metrics import binary_metrics
from algorithms.hybrid.hybrid import fusion_rule

REPORT = config.REPORTS / "final_test.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-understand-this-is-a-second-look", action="store_true", dest="again")
    args = ap.parse_args()
    if REPORT.is_file() and not args.again:
        raise SystemExit(f"{REPORT} exists: the final test was already run. Results must not be used for tuning.")
    records = protocol.final_test_records("report-only, no changes afterwards")
    rule = fusion_rule()
    rows, start = [], time.time()
    for i, r in enumerate(records, 1):
        clip = C.load_clip(r["path"])
        frames, times = C.decode_windows(r["path"])
        centres, ws = M.scan_windows(frames, times)
        s = dict(svm=SVM.svm_score(clip), mlp=MLP.mlp_score(clip), movinet_clip=M.clip_score(clip),
                 movinet_window=M.video_score(ws))
        fused = sum(w * s[k] for k, w in rule["weights"].items()) / sum(rule["weights"].values())
        peak = float(centres[int(np.argmax(ws))])
        rows.append(dict(video=r["video_id"], label=r["label"], event=r["event_time"], peak=peak, fused=fused, **s))
        print(f"{i}/{len(records)} ({time.time() - start:.0f}s)", flush=True)
    y = [r["label"] for r in rows]
    caught = [r for r in rows if r["label"] and r["fused"] >= rule["threshold"] and r["event"] is not None]
    errs = [abs(r["peak"] - r["event"]) for r in caught]
    report = dict(note="One-time report-only run. Settings were fixed on validation before this run; "
                       "nothing may be changed because of these numbers.",
                  fusion_rule=rule, decision=binary_metrics(y, [r["fused"] for r in rows], rule["threshold"]),
                  models={k: binary_metrics(y, [r[k] for r in rows]) for k in ("svm", "mlp", "movinet_clip", "movinet_window")},
                  timing=dict(caught=len(caught), median_error_s=round(float(np.median(errs)), 2) if errs else None,
                              within_2s=round(float(np.mean(np.array(errs) <= 2)), 3) if errs else None),
                  localisation="not measured on test: there are no object boxes for test videos",
                  videos=rows)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "videos"}, indent=1))


if __name__ == "__main__":
    main()
