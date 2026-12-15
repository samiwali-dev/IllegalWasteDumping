"""Can "watch the people; raise an event when one drops something" detect dumping on its own?

Runs over the WHOLE of every VALIDATION video (80: dumping and not dumping), with no help from the window model.
Every object track that passes the basic drop rule (owned, owner moved away, still, persists, not inside an
actor) is saved once with the value of each extra check, so rule variants are compared on identical candidates:
  base        near_birth, actor_left, static, persist, inside_actor
  +late       appeared after the opening second
  +alone      seen alone >= 2 s after the owner's last contact, or until the clip ends if it ends sooner
  +ghost      not an actor's own silhouette (a missed detection)
  +shaky      not mostly in frames where the camera moved
  full        all of the above (= locator.is_drop with scene)
Per variant, with the video labels: a video counts as "dumping" when it has at least one drop; precision,
recall, F1, and |drop release - annotated time| on found dumping videos. Choosing a variant on these numbers
makes them optimistic (same 80 videos). The official test videos are refused by protocol.
Writes reports/drop_detector.json (or --out).  Usage:  python wastewatch/evaluation/drop_detector_eval.py [--out NAME]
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

VARIANTS = {
    "base": [],
    "base+late": ["late"],
    "base+late+alone": ["late", "alone"],
    "base+late+ghost": ["late", "ghost"],
    "base+late+shaky": ["late", "shaky"],
    "full": ["late", "alone", "ghost", "shaky"],
    # locator.is_drop uses base+late+alone (chosen on these same videos: optimistic)
}


def candidates_in(path):
    scene = L.build_scene(path, skip_shaky=False)
    moved = scene.camera_moved if scene.camera_moved is not None else np.zeros(len(scene.times), bool)
    out = []
    for tr in scene.tracks:
        if len(tr.obs) < 3:
            continue
        f = L.track_features(scene, tr, None)
        if not (f["near_birth"] >= 0.5 and f["actor_left"] >= 0.5 and f["static"] >= 0.5 and f["persist"] >= 0.3
                and f["inside_actor"] < 0.5):
            continue
        own = L.owner(scene, tr)
        release, _, _ = L.release_and_evidence(scene, tr)
        out.append(dict(release=round(release, 2), owner=L.owner_kind(own["cls"]) if own else None,
                        late=bool(f["late_birth"] >= 1), alone=bool(L.alone_long_enough(scene, tr)),
                        ghost=not L.is_ghost(scene, tr),
                        shaky=bool(np.mean([moved[o.k] for o in tr.obs]) < 0.5)))
    return out, float(scene.times[-1])


def evaluate(rows, checks):
    found = {r["video"]: [c for c in r["candidates"] if all(c[k] for k in checks)] for r in rows}
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    tp = sum(bool(found[r["video"]]) for r in pos)
    fp = sum(bool(found[r["video"]]) for r in neg)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / len(pos) if pos else 0.0
    errs = [min(abs(c["release"] - r["event_time"]) for c in found[r["video"]])
            for r in pos if found[r["video"]] and r["event_time"] is not None]
    return dict(tp=tp, fp=fp, fn=len(pos) - tp, tn=len(neg) - fp, precision=round(p, 3), recall=round(rc, 3),
                f1=round(2 * p * rc / (p + rc), 3) if p + rc else 0.0,
                time_error_median_s=round(float(np.median(errs)), 2) if errs else None,
                time_within_2s=round(float(np.mean(np.array(errs) <= 2)), 3) if errs else None)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="drop_detector", help="report name in reports/ (without .json)")
    args = ap.parse_args()
    rows = []
    for i, v in enumerate(protocol.validation_videos(), 1):
        t0 = time.time()
        cands, duration = candidates_in(v.path)
        rows.append(dict(video=v.video_id, label=int(v.label), event_time=v.event_time, duration=round(duration, 1),
                         candidates=cands, seconds=round(time.time() - t0, 1)))
        print(i, v.video_id, v.label, len(cands), flush=True)
    report = dict(
        data="MIVIA validation (80 videos, the same split used for model selection: optimistic)",
        rule="locator drop rule, default weights, whole video, no window-model input; see VARIANTS in the script",
        videos=len(rows), variants={name: evaluate(rows, checks) for name, checks in VARIANTS.items()}, rows=rows)
    report["tracker"] = __import__("algorithms.people_detector.actors", fromlist=["TRACKER"]).TRACKER
    (config.REPORTS / f"{args.out}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["variants"], indent=1))


if __name__ == "__main__":
    main()
