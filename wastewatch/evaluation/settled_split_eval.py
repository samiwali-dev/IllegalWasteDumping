"""Does splitting off the settled end of drifting tracks (tracks.split_settled) help, and should drops rank first?

Found on vid0290 (validation): in a dark scene the person detector missed two people, so their bodies and the
bags formed one drifting region that settled on the bags. It never looked "still", and the locator chose a street
lamp instead. Checked here on all VALIDATION videos, never the official test videos:

  drop rule (80 videos, whole video, as drop_detector_eval.py, rule = locator.is_drop):
      without / with split_settled -> videos with a drop, precision, recall, F1
  locator choice (40 dumping videos, around the annotated time, as locator_diagnostics.py):
      split off/on  x  ranking by score / drops first -> release within 2 s, median error, drop chosen
Choosing on these numbers makes them optimistic (same videos).
Writes reports/settled_split.json.  Usage:  python wastewatch/evaluation/settled_split_eval.py [--locator-only]
(--locator-only: the 40 dumping videos and ranking variants only; writes reports/settled_split_ranking.json)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config, protocol
from algorithms.locator import locator as L
from algorithms.locator import tracks as T

# The locator now splits tracks itself; scenes are built without it here so "off" stays the old behaviour.
SPLIT = T.split_settled
T.split_settled = lambda tracks, **kw: list(tracks)


def with_tracks(scene, tracks):
    s = L.Scene(scene.frames, scene.times, scene.scale, scene.actors, tracks, scene.width, scene.height)
    s.camera_moved = scene.camera_moved
    return s


def drop_videos(scene):
    return any(L.is_drop(L.track_features(scene, tr, None), scene, tr) for tr in scene.tracks if len(tr.obs) >= 3)


def choices(scene, peak):
    weights, _ = L._weights()
    rows = []
    for tr in scene.tracks:
        if len(tr.obs) < 3:
            continue
        f = L.track_features(scene, tr, peak)
        rows.append((L.score(f, weights), tr, f, L.is_drop(f, scene, tr), L.retrieved(scene, tr)))
    if not rows:
        return {}
    keys = {"score": lambda r: (r[2]["near_birth"] < 0.15, -r[0]),
            "drops_first": lambda r: (r[2]["near_birth"] < 0.15, not r[3], -r[0]),
            "retrieved_last": lambda r: (r[2]["near_birth"] < 0.15, r[4], -r[0])}
    out = {}
    for name, key in keys.items():
        s, tr, f, d, _ = min(rows, key=key)
        out[name] = dict(release=round(L.release_and_evidence(scene, tr)[0], 2), drop=bool(d))
    return out


def summary_drop(rows, key):
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    tp, fp = sum(r[key] for r in pos), sum(r[key] for r in neg)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / len(pos)
    return dict(tp=tp, fp=fp, precision=round(p, 3), recall=round(rc, 3),
                f1=round(2 * p * rc / (p + rc), 3) if p + rc else 0.0)


def summary_loc(rows, key):
    errs = np.array([abs(r[key]["release"] - r["event_time"]) for r in rows if key in r])
    return dict(videos=len(errs), release_within_2s=round(float(np.mean(errs <= 2)), 3),
                release_median_error_s=round(float(np.median(errs)), 2),
                drop_chosen=sum(r[key]["drop"] for r in rows if key in r))


def main():
    locator_only = "--locator-only" in sys.argv     # second run: ranking variants only
    drop_rows, loc_rows = [], []
    for i, v in enumerate(protocol.validation_videos(), 1):
        t0 = time.time()
        if locator_only and v.label != 1:
            continue
        sc = L.build_scene(v.path) if not locator_only else None
        if locator_only:
            drop_rows.append(dict(video=v.video_id, label=1, off=False, on=False))
        else:
            drop_rows.append(dict(video=v.video_id, label=int(v.label), off=drop_videos(sc),
                                  on=drop_videos(with_tracks(sc, SPLIT(sc.tracks)))))
        if v.label == 1 and v.event_time is not None:
            sc = L.build_scene(v.path, around=v.event_time)
            row = dict(video=v.video_id, event_time=v.event_time)
            for split, tracks in (("off", sc.tracks), ("on", SPLIT(sc.tracks))):
                for rank, c in choices(with_tracks(sc, tracks), v.event_time).items():
                    row[f"split_{split}/{rank}"] = c
            loc_rows.append(row)
        print(i, v.video_id, json.dumps(drop_rows[-1]), json.dumps(loc_rows[-1]) if v.label == 1 else "",
              round(time.time() - t0, 1), flush=True)
    variants = [f"split_{s}/{r}" for s in ("off", "on") for r in ("score", "drops_first", "retrieved_last")]
    report = dict(
        data="MIVIA validation (80 videos; locator part: the 40 dumping videos). Same videos used to choose: optimistic",
        drop_rule={"without_split": summary_drop(drop_rows, "off"), "with_split": summary_drop(drop_rows, "on")},
        locator={k: summary_loc(loc_rows, k) for k in variants},
        drop_rows=drop_rows, locator_rows=loc_rows)
    if locator_only:
        report.pop("drop_rule")
        report["drop_rows"] = []
    (config.REPORTS / ("settled_split_ranking.json" if locator_only else "settled_split.json")).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("drop_rule", "locator") if k in report}, indent=1))


if __name__ == "__main__":
    main()
