"""Locator diagnostics on VALIDATION dumping videos (no object labels needed).

For each video, the locator runs around the annotated event time. The script writes a picture of the frame at
the chosen release moment with people (green), vehicles (blue), moving actors no detector named (yellow), the chosen object (red) and the
runners-up (orange), plus simple proxy measurements:
  * release_error_s: |chosen release time - annotated event time|
  * birth_actor: class of the nearest actor (relative to its height) in the 1.5 s before the object first appeared
  * birth_gap_h: that gap divided by the actor's height (scale-aware: 0 = touching, 1 = one body height)
  * person_near_event: was a person detected within 2 s of the annotated time
These are proxies, not accuracy: only labelled boxes can measure the locator.
Output: reports/locator_diag/<video>.jpg and reports/locator_diag/summary.json
Usage:  python wastewatch/evaluation/locator_diagnostics.py [--limit N] [--tag name]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config, protocol
from algorithms.locator import locator as L
from algorithms.common.geometry import gap

PERSON = 0


def nearest_actor(scene, k, box):
    """Closest actor over the 1.5 s before the object's first sighting (it may have been hidden by them)."""
    best = (None, np.inf, None)
    for kk in range(max(0, k - 15), min(len(scene.times), k + 3)):
        a = scene.actors[kk]
        for b, c in zip(a.boxes, a.classes):
            h = float(b[3] - b[1])
            g = gap(box, [b])
            if h and g / h < (best[1] / best[2] if best[2] else np.inf):
                best = (int(c), g, h)
    return best


def draw(scene, k, cands, title):
    img = scene.frames[k].copy()
    a = scene.actors[k]
    for b, c in zip(a.boxes, a.classes):
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (60, 200, 60) if c == PERSON else (0, 230, 255) if c == 99 else (220, 120, 40), 2)
    for i, c in enumerate(cands[::-1]):
        b = [v * scene.scale for v in c["box"]]
        col = (0, 0, 255) if i == len(cands) - 1 else (0, 165, 255)
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    videos = [v for v in protocol.validation_videos() if v.label == 1 and v.event_time is not None]
    if args.limit:
        videos = videos[:args.limit]
    out = config.REPORTS / f"locator_diag{('_' + args.tag) if args.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, v in enumerate(videos, 1):
        scene = L.build_scene(v.path, around=v.event_time)
        found = L.locate(peak_time=v.event_time, scene=scene)
        best = found["best"]
        row = dict(video=v.video_id, event_time=v.event_time, method=found["method"], n_tracks=found["n_tracks"],
                   person_near_event=bool(any((scene.actors[k].classes == PERSON).any()
                                              for k in range(len(scene.times)) if abs(scene.times[k] - v.event_time) <= 2)))
        if best:
            kb = int(np.argmin(np.abs(scene.times - best["first_seen"])))
            cls, g, h = nearest_actor(scene, kb, [x * scene.scale for x in best["box"]])
            row.update(release_time=best["release_time"], release_error_s=round(abs(best["release_time"] - v.event_time), 2),
                       birth_actor=None if cls is None else ("person" if cls == PERSON else "moving" if cls == 99 else "vehicle"),
                       birth_gap_h=None if not np.isfinite(g) or not h else round(g / h, 2), score=best["score"],
                       box=best["box"], features=best["features"],
                       owner=best.get("owner"), drop=best.get("drop"), kind=best.get("kind"))
            k = int(np.argmin(np.abs(scene.times - best["release_time"])))
            title = f"{v.video_id} ann {v.event_time:.1f}s rel {best['release_time']:.1f}s"
            cv2.imwrite(str(out / f"{v.video_id[:-4]}.jpg"), draw(scene, k, found["candidates"], title))
        rows.append(row)
        print(i, json.dumps({k: row.get(k) for k in ("video", "release_error_s", "birth_actor", "birth_gap_h", "person_near_event")}), flush=True)
    located = [r for r in rows if "release_time" in r]
    errs = np.array([r["release_error_s"] for r in located])
    summary = dict(
        videos=len(rows), located=len(located),
        release_within_2s=round(float(np.mean(errs <= 2)), 3) if len(errs) else None,
        release_median_error_s=round(float(np.median(errs)), 2) if len(errs) else None,
        born_next_to_person=round(float(np.mean([r["birth_actor"] == "person" and r["birth_gap_h"] is not None and r["birth_gap_h"] <= 0.5 for r in located])), 3) if located else None,
        born_next_to_vehicle=round(float(np.mean([r["birth_actor"] == "vehicle" and r["birth_gap_h"] is not None and r["birth_gap_h"] <= 0.5 for r in located])), 3) if located else None,
        owner_kinds={k: sum((r.get("owner") or {}).get("kind") == k for r in located) for k in ("person", "moving", "vehicle", None)},
        drops=sum(bool(r.get("drop")) for r in located),
        note="Proxy measurements only (no object labels); release time is compared with the annotated event time.",
        rows=rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))


if __name__ == "__main__":
    main()
