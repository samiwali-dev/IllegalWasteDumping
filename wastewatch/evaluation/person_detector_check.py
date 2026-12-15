"""How often does the person detector see the person in VALIDATION dumping videos, and does a higher input
resolution help?

For each of the 40 validation dumping videos, 5 frames around the annotated event time (-2, -1, 0, +1, +2 s) at
source resolution are run through YOLOv8n COCO (person class) with three settings: 640 px / conf 0.25 (what the
locator used until 2026-12-06), 1280 px / conf 0.25 and 1280 px / conf 0.10. Counts frames with at least one person.
Writes reports/person_detector_check.json. Validation videos only (protocol).
Usage:  python wastewatch/evaluation/person_detector_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config, protocol, video as V
from algorithms.people_detector import actors

SETTINGS = {"640_conf0.25": dict(imgsz=640, conf=0.25), "1280_conf0.25": dict(imgsz=1280, conf=0.25),
            "1280_conf0.10": dict(imgsz=1280, conf=0.10)}


def main():
    from ultralytics import YOLO
    model = YOLO(str(actors.MODEL_PATH))
    rows = []
    for v in protocol.validation_videos():
        if v.label != 1 or v.event_time is None:
            continue
        frames = [f for f in V.frames_at(v.path, [max(0.0, v.event_time + d) for d in (-2, -1, 0, 1, 2)]) if f is not None]
        row = dict(video=v.video_id, frames=len(frames))
        for name, kw in SETTINGS.items():
            res = model.predict(frames, classes=[0], device=config.device(), verbose=False, **kw)
            row[name] = sum(len(r.boxes) > 0 for r in res)
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = {name: dict(videos_with_no_person_in_any_frame=sum(r[name] == 0 for r in rows),
                          frames_with_person=sum(r[name] for r in rows), frames=sum(r["frames"] for r in rows))
               for name in SETTINGS}
    report = dict(data="MIVIA validation dumping videos, 5 frames around the annotated time", videos=len(rows),
                  summary=summary, rows=rows,
                  note="Many MIVIA people are privacy-blurred by the dataset or inside vehicles; a detector cannot "
                       "see a blurred person, which is why the locator also uses moving figures.")
    (config.REPORTS / "person_detector_check.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
