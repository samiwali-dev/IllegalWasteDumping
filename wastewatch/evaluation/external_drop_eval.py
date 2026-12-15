"""Outside test of the drop rule and the locator's box on ABODA (abandoned objects), with our own labels.

ABODA was never used to choose anything, so this is the first measurement of "where" against real boxes
on videos the rules were not tuned on. Keep it that way: do NOT change thresholds or weights after looking
at these numbers and then report the new numbers as an outside test (they would be optimistic like the
validation numbers).

For each labelled video, the whole video goes through the production drop rule (locator.is_drop with the
live weights: artifacts/locator.json if present, else the defaults; no window-model input). Each drop gives a release time and the object's box (source pixels, at
the evidence frame). Against the label:
  found      each labelled item is paired with at most one drop whose box overlaps it with IoU >= 0.3
             (item not visible: |time| <= 3 s); a video may hold several items
  top hit    the highest-scoring drop is one of the items
  time error |release - labelled moment| for each paired item
  extra      drops that are not a hit (false alarms), also per minute of video
  videos labelled "nothing left behind": any drop is a false alarm
Writes reports/external_<dataset>.json.  Usage:  python wastewatch/evaluation/external_drop_eval.py [--dataset aboda]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config, external, labels
from algorithms.locator import locator as L
from algorithms.common.geometry import iou

HIT_IOU = 0.3
HIDDEN_TIME_S = 3.0


def drops_in(path) -> tuple[list[dict], float]:
    scene = L.build_scene(path)
    weights, _ = L._weights()
    out = []
    for tr in scene.tracks:
        if len(tr.obs) < 3:
            continue
        f = L.track_features(scene, tr, None)
        if not L.is_drop(f, scene, tr):
            continue
        release, ev_t, ev_k = L.release_and_evidence(scene, tr)
        ob = next((o for o in tr.obs if o.k == ev_k), tr.obs[-1])
        box = [round(float(v) / scene.scale, 1) for v in ob.box]          # work px -> source px
        own = L.owner(scene, tr)
        out.append(dict(release=round(release, 2), evidence_t=round(ev_t, 2), box=box,
                        score=round(L.score(f, weights), 3), owner=L.owner_kind(own["cls"]) if own else None))
    return sorted(out, key=lambda d: -d["score"]), float(scene.times[-1])


def _match(item: dict, d: dict) -> tuple[bool, float]:
    """Is drop d this labelled item? Returns (hit, overlap used to pair them)."""
    if item["box"] is not None:
        o = iou(d["box"], item["box"])
        return o >= HIT_IOU, o
    dt = abs(d["release"] - item["release_time"])
    return dt <= HIDDEN_TIME_S, 1.0 - dt / (HIDDEN_TIME_S + 1)


def judge(label: dict, drops: list[dict]) -> dict:
    """Pairs drops with labelled items one to one, as in detection benchmarks: drops are taken by score
    (highest first, as the platform ranks them) and each takes the unpaired item it overlaps most.
    A second drop on an already paired item, and every unpaired drop, is a false alarm."""
    items = labels.objects(label)
    if not label["abandoned"] or not items:
        return dict(items=0, found=0, hit=None, top_hit=None, item_results=[], extra=len(drops))
    item_of, drop_of = {}, {}
    for j in sorted(range(len(drops)), key=lambda j: -drops[j].get("score", 0.0)):
        options = [(m[1], i) for i, it in enumerate(items) if i not in item_of and (m := _match(it, drops[j]))[0]]
        if options:
            i = max(options)[1]
            item_of[i], drop_of[j] = j, i
    results = []
    for i, it in enumerate(items):
        best = max((iou(d["box"], it["box"]) for d in drops), default=0.0) if it["box"] is not None else None
        j = item_of.get(i)
        results.append(dict(release_time=it["release_time"], box=it["box"], found=j is not None,
                            best_iou=None if best is None else round(float(best), 3),
                            time_error_s=None if j is None else round(abs(drops[j]["release"] - it["release_time"]), 2)))
    return dict(items=len(items), found=len(item_of), hit=bool(item_of), top_hit=bool(drops) and max(range(len(drops)), key=lambda j: drops[j].get("score", 0.0)) in drop_of,
                item_results=results, extra=len(drops) - len(drop_of))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aboda", choices=sorted(external.SETS))
    ap.add_argument("--rejudge", action="store_true",
                    help="reuse the drops saved in the last report (labels changed, detector did not)")
    args = ap.parse_args()
    done = labels.all_external(args.dataset)
    if not done:
        sys.exit(f"No labels yet in {config.LABELS_EXTERNAL / args.dataset}: label the videos on /label/ first")
    out = config.REPORTS / f"external_{args.dataset}.json"
    saved = {}
    if args.rejudge and out.is_file():
        saved = {r["video"]: r for r in json.loads(out.read_text(encoding="utf-8"))["rows"]}
    rows = []
    for v in external.videos(args.dataset):
        label = done.get(v.video_id)
        if label is None:
            continue
        t0 = time.time()
        if v.video_id in saved:
            drops, duration = saved[v.video_id]["drops"], saved[v.video_id]["duration"]
        else:
            drops, duration = drops_in(v.path)
        rows.append(dict(video=v.video_id, abandoned=label["abandoned"], duration=round(duration, 1), drops=drops,
                         **judge(label, drops), seconds=round(time.time() - t0, 1)))
        r = rows[-1]
        print(v.video_id, f"items {r['found']}/{r['items']}", "drops", len(drops), "top", r["top_hit"],
              "iou", [x["best_iou"] for x in r["item_results"]], "dt", [x["time_error_s"] for x in r["item_results"]],
              flush=True)
    pos = [r for r in rows if r["abandoned"]]
    neg = [r for r in rows if not r["abandoned"]]
    errs = [x["time_error_s"] for r in pos for x in r["item_results"] if x["time_error_s"] is not None]
    minutes = sum(r["duration"] for r in rows) / 60
    summary = dict(
        videos_labelled=len(rows), with_object_left=len(pos), with_nothing_left=len(neg),
        items_labelled=sum(r["items"] for r in pos), items_found=sum(r["found"] for r in pos),
        videos_with_an_item_found=sum(bool(r["hit"]) for r in pos), top_pick_found=sum(bool(r["top_hit"]) for r in pos),
        any_drop_on_object_videos=sum(bool(r["drops"]) for r in pos),
        false_alarm_videos_nothing_left=sum(bool(r["drops"]) for r in neg),
        extra_drops=sum(r["extra"] for r in rows), extra_drops_per_minute=round(sum(r["extra"] for r in rows) / minutes, 2)
        if minutes else None,
        time_error_median_s=round(float(np.median(errs)), 2) if errs else None,
        hit_rule=f"IoU >= {HIT_IOU} with a labelled box (hidden object: within {HIDDEN_TIME_S} s); one drop per item")
    report = dict(data=f"{args.dataset} (outside test set, never used for tuning; labels by the project)",
                  source=external.SETS[args.dataset]["source"],
                  rule=f"locator.is_drop, {L._weights()[1]}, whole video, no window-model input",
                  tracker=__import__("algorithms.people_detector.actors", fromlist=["TRACKER"]).TRACKER,
                  summary=summary, rows=rows)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if len(rows) < len(external.videos(args.dataset)):
        print(f"Note: only {len(rows)} of {len(external.videos(args.dataset))} videos are labelled.")


if __name__ == "__main__":
    main()
