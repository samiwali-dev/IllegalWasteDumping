"""Timeline-coverage benchmark: what do the Fast / Balanced / High modes cost and change?

On the 80 VALIDATION videos (official test unused), for each mode, the streaming engine
(engine/timeline.py) decodes the full video and scans it with the window model. Reported per mode:
  * video-level classification of the window model alone (top-2 window mean, threshold 0.5): AUC, macro-F1
  * WHEN: |strongest window centre - annotated event time| on dumping videos (median, share within 2 s)
  * coverage: windows per video, hop, share of decoded frames that entered at least one window
  * cost: wall time per video and per video-second (decode + model), peak process memory
The same windows feed the hybrid engine, so this measures the effect of temporal sampling on recall.
Output: reports/benchmark_modes.json
Usage:  python wastewatch/evaluation/benchmark_modes.py [--limit N]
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
from wastewatch.engine import timeline as TL
from algorithms.movinet import movinet as M
from algorithms.common.metrics import binary_metrics


def main():
    import psutil
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    videos = protocol.validation_videos()
    if args.limit:
        videos = videos[:args.limit // 2] + videos[-args.limit // 2:]
    model = M.load(M.WINDOW_PATH)
    proc = psutil.Process()
    report = dict(protocol="80 validation videos (official train); official test unused", device=config.device(), modes={})
    for mode in ("fast", "balanced", "high"):
        rows, peak_rss = [], 0
        for i, v in enumerate(videos, 1):
            t0 = time.perf_counter()
            r = TL.scan(v.path, mode, model=model)
            dt = time.perf_counter() - t0
            peak_rss = max(peak_rss, proc.memory_info().rss)
            k = int(np.argmax(r.scores))
            rows.append(dict(video=v.video_id, label=v.label, event=v.event_time, score=M.video_score(r.scores),
                             peak=float(r.centres[k]), seconds=dt, duration=r.duration, windows=r.windows,
                             coverage=r.frames_in_windows / max(1, r.frames_decoded)))
            print(f"{mode} {i}/{len(videos)} {v.video_id} {dt:.1f}s", flush=True)
        y = [r["label"] for r in rows]
        errs = [abs(r["peak"] - r["event"]) for r in rows if r["label"] and r["event"] is not None and r["event"] <= r["duration"]]
        report["modes"][mode] = dict(
            classification=binary_metrics(y, [r["score"] for r in rows]),
            when=dict(videos=len(errs), median_error_s=round(float(np.median(errs)), 2), within_2s=round(float(np.mean(np.array(errs) <= 2)), 3),
                      within_1s=round(float(np.mean(np.array(errs) <= 1)), 3)),
            coverage=dict(windows_per_video=round(float(np.mean([r["windows"] for r in rows])), 1),
                          frames_in_windows=round(float(np.mean([r["coverage"] for r in rows])), 3)),
            cost=dict(seconds_per_video=round(float(np.mean([r["seconds"] for r in rows])), 2),
                      seconds_per_video_second=round(float(sum(r["seconds"] for r in rows) / sum(r["duration"] for r in rows)), 3),
                      realtime_factor=round(float(sum(r["duration"] for r in rows) / sum(r["seconds"] for r in rows)), 1),
                      peak_process_rss_mb=round(peak_rss / 2**20)),
            rows=rows)
        print(mode, json.dumps({k: v for k, v in report["modes"][mode].items() if k != "rows"}), flush=True)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "benchmark_modes.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
