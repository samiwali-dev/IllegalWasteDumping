"""Hybrid analysis of one recorded video (the platform's main AI path).

Stages
  1 timeline   streaming decode of every frame; whole-video clip + overlapping 3 s windows (timeline.py)
  2 models     SVM, MLP and clip-MoViNet on the whole-video clip; window-MoViNet over the timeline
  3 events     hysteresis segmentation of the window timeline -> event proposals (events.py)
  4 decide     hybrid stacker probability per proposal (calibrated on validation)
  5 locate     release locator around each kept proposal: object track, release time, interpretation
  6 name       waste detector on the object (Unknown below the confidence setting)
  7 evidence   privacy-masked package + incident record for each candidate / uncertain event
Results are review candidates for staff, never proof of an offence.
"""
from __future__ import annotations

import time

import numpy as np

from wastewatch import config, incidents, settings_store
from wastewatch.engine import timeline as TL
from algorithms.hybrid import hybrid as E
from algorithms.svm import svm as SVM
from algorithms.mlp import mlp as MLP
from algorithms.common.metrics import save_report
from algorithms.movinet import movinet as M
from wastewatch.waste.catalog import unidentified

ALL_MODELS = ("svm", "mlp", "movinet_clip", "movinet_window")


def interpret(best: dict | None) -> str:
    """Rule-based reading of the object track (documented in AI_RESEARCH.md; not validated with labels)."""
    if best is None:
        return "no_object_located"
    f = best["features"]
    if best.get("retrieved"):
        return "object_retrieved"
    if f["late_birth"] == 0 and f["near_birth"] < 0.3:
        return "pre_existing"
    if f["near_birth"] < 0.15:
        # No detected person (or vehicle) was near the object when it appeared: the box is only a guess,
        # often a distant change in the scene. Shown as such; never a littering candidate on its own.
        return "no_actor_nearby"
    if f["persist"] >= 0.4 and f["static"] >= 0.5 and (f["actor_left"] >= 0.2 or f["near_birth"] >= 0.5):
        return "left_behind"
    return "unclear"


def _downsample(centres, scores, limit=600):
    if len(centres) <= limit:
        return [dict(t=round(float(c), 2), score=round(float(s), 4)) for c, s in zip(centres, scores)]
    edges = np.linspace(centres[0], centres[-1], limit + 1)
    idx = np.clip(np.searchsorted(edges, centres, side="right") - 1, 0, limit - 1)
    out = []
    for b in range(limit):
        m = idx == b
        if m.any():
            k = np.flatnonzero(m)[np.argmax(scores[m])]   # keep the maximum: never hide a peak
            out.append(dict(t=round(float(centres[k]), 2), score=round(float(scores[k]), 4)))
    return out


def run(path, *, analysis_id: str, mode: str = "balanced", models=ALL_MODELS, source: dict | None = None,
        progress=None, cancelled=None, create_incidents: bool = True, cfg: dict | None = None) -> dict:
    cfg = cfg or settings_store.all_settings()
    progress = progress or (lambda f, s: None)
    models = tuple(m for m in models if m in ALL_MODELS) or ALL_MODELS
    timings, errors = {}, []
    t = time.perf_counter()

    # 1-2 timeline + window model (always runs: it is what finds WHEN)
    tl = TL.scan(path, mode, progress=lambda f, s: progress(0.05 + 0.5 * f, "timeline"), cancelled=cancelled)
    timings["timeline"] = round(time.perf_counter() - t, 3)
    if tl.duration > cfg["analysis.max_video_minutes"] * 60:
        raise ValueError(f"Video longer than the {cfg['analysis.max_video_minutes']} minute limit")
    scores = {}
    if "movinet_window" in models:
        scores["movinet_window"] = M.video_score(tl.scores)
    progress(0.56, "models")
    for name, fn in (("svm", SVM.svm_score), ("mlp", MLP.mlp_score), ("movinet_clip", M.clip_score)):
        if name in models and tl.clip is not None:
            t = time.perf_counter()
            try:
                scores[name] = float(fn(tl.clip))
            except Exception as exc:
                errors.append(f"{name}: {exc}")
            timings[name] = round(time.perf_counter() - t, 3)
    if cancelled and cancelled():
        raise TL.Cancelled()

    # 3-4 event proposals and hybrid decision
    threshold, margin = cfg["analysis.event_threshold"], cfg["analysis.uncertain_margin"]
    video_prob, fusion_method = E.hybrid_probability(scores)
    proposals = E.segment(tl.centres, tl.scores, on=0.35) if len(tl.scores) else []
    peak_i = int(np.argmax(tl.scores)) if len(tl.scores) else None
    peak_t = float(tl.centres[peak_i]) if peak_i is not None else None
    if peak_t is not None and video_prob >= threshold - margin and not any(p["start"] <= peak_t <= p["end"] for p in proposals):
        # The whole-video models are confident but no window crossed the proposal level:
        # keep one event at the strongest window so the incident is not lost (its time is less certain).
        proposals.append(dict(start=max(0.0, peak_t - 1.5), end=peak_t + 1.5, peak_time=round(peak_t, 2),
                              peak_score=round(float(tl.scores[peak_i]), 4), window_score=round(float(tl.scores[peak_i]), 4),
                              windows=1, video_level=True))
    proposals.sort(key=lambda p: -p["window_score"])
    proposals = proposals[:cfg["analysis.max_events"]]
    if tl.duration:   # windows are padded; an event never ends after the video does
        for p in proposals:
            p["end"] = round(min(p["end"], float(tl.duration)), 2)
            p["start"] = round(min(p["start"], p["end"]), 2)

    events, created = [], []
    for n, p in enumerate(proposals):
        event_scores = dict(scores, movinet_window=p["window_score"]) if "movinet_window" in scores else dict(scores)
        prob, _ = E.hybrid_probability(event_scores)
        event = dict(p, probability=round(prob, 4), interpretation=None, verdict="dismissed", located=None, item=None, kind=None)
        if cancelled and cancelled():
            raise TL.Cancelled()
        if prob >= threshold - margin:
            progress(0.6 + 0.3 * n / max(1, len(proposals)), "locating")
            t = time.perf_counter()
            try:
                from algorithms.locator import locator
                found = locator.locate(path, p["peak_time"])
                best = found["best"]
                event["located"] = best and {k: best[k] for k in ("box", "score", "release_time", "evidence_time", "first_seen",
                                                                   "last_seen", "features", "trajectory", "retrieved", "owner", "drop", "kind")}
                event["locator_method"] = found["method"]
                event["interpretation"] = interpret(best)
                event["kind"] = best["kind"] if best and best.get("drop") else None
                event["item"] = _name(path, best, cfg["waste.min_confidence"])
            except Exception as exc:
                errors.append(f"locator@{p['peak_time']}s: {exc}")
                event["interpretation"] = "no_object_located"
            timings[f"locate_{n}"] = round(time.perf_counter() - t, 3)
            event["verdict"] = E.verdict(prob, threshold, margin, event["interpretation"])
        events.append(event)
        if cancelled and cancelled():
            raise TL.Cancelled()

    events = merge_same_object(sorted(events, key=lambda e: e["peak_time"]))
    if create_incidents:
        keep = [e for e in events if e["verdict"] in ("littering_candidate", "uncertain")]
        for n, e in enumerate(keep):
            if cancelled and cancelled():
                raise TL.Cancelled()
            progress(0.9 + 0.09 * n / max(1, len(keep)), "evidence")
            created.append(_incident(path, analysis_id, source, mode, e, tl, cfg))
            e["incident_id"] = created[-1]["id"]

    decision = any(e["verdict"] == "littering_candidate" for e in events)
    return dict(
        analysis_id=analysis_id, engine_version=config.ENGINE_VERSION, mode=mode, models_used=list(models),
        video=dict(duration=tl.duration, fps=round(tl.fps, 3), frames=tl.frame_count, width=tl.width, height=tl.height),
        coverage=dict(frames_decoded=tl.frames_decoded, frames_in_windows=tl.frames_in_windows, windows=tl.windows,
                      window_seconds=3.0, hop_seconds=round(tl.stride / 8.0 / tl.phases, 3), phases=tl.phases,
                      fraction_of_frames_in_windows=round(tl.frames_in_windows / max(1, tl.frames_decoded), 3)),
        models={k: dict(score=round(v, 4), prediction=int(v >= 0.5)) for k, v in scores.items()},
        decision=dict(littering_candidate=decision, video_probability=round(video_prob, 4), fusion=fusion_method,
                      threshold=threshold, uncertain_margin=margin,
                      events=len(events), candidates=sum(e["verdict"] == "littering_candidate" for e in events),
                      uncertain=sum(e["verdict"] == "uncertain" for e in events)),
        timeline=_downsample(tl.centres, tl.scores), events=events,
        incidents=[i["id"] for i in created], errors=errors,
        timings=dict(timings, decode=tl.timings.get("decode"), window_model=tl.timings.get("model")),
        note="Review candidates for staff, not proof of an offence.")


def merge_same_object(events: list[dict]) -> list[dict]:
    """Two proposals whose locator found the same object (release within 3 s, box IoU >= 0.4) describe one
    incident: keep the more probable one, widen its span, and record the merged proposal."""
    from wastewatch.incidents import iou
    out: list[dict] = []
    for e in events:
        loc = e.get("located")
        twin = None
        if loc:
            for o in out:
                ol = o.get("located")
                if ol and abs(ol["release_time"] - loc["release_time"]) <= 3.0 and iou(ol["box"], loc["box"]) >= 0.4:
                    twin = o
                    break
        if twin is None:
            out.append(e)
            continue
        rank = {"littering_candidate": 2, "uncertain": 1, "dismissed": 0}   # never lose a candidate in a merge
        key = lambda x: (rank.get(x.get("verdict"), 0), x["probability"])
        keep, drop = (twin, e) if key(twin) >= key(e) else (e, twin)
        merged = dict(keep, start=min(twin["start"], e["start"]), end=max(twin["end"], e["end"]),
                      merged_peaks=sorted(set(keep.get("merged_peaks", [keep["peak_time"]]) + drop.get("merged_peaks", [drop["peak_time"]]))))
        out[next(i for i, o in enumerate(out) if o is twin)] = merged
    return out


def _name(path, best, min_conf):
    if best is None:
        return None
    named = best.get("item")
    if named is None:
        from wastewatch import video as V
        from algorithms.waste_detector import waste
        frame = V.frames_at(path, [best["evidence_time"]])[0]
        named = waste.name_region(frame, best["box"])
    if not named or (named.get("confidence") or 0) < min_conf:
        return dict(unidentified(), confidence=named.get("confidence") if named else None, below_threshold=bool(named))
    return {k: v for k, v in named.items() if k != "bbox_xyxy"}


def _incident(path, analysis_id, source, mode, e, tl, cfg) -> dict:
    from wastewatch.engine import evidence
    iid = incidents.new_id()
    located = e.get("located")
    focus = (located or {}).get("release_time") or e["peak_time"]
    try:
        manifest = evidence.build(iid, path, located, start=min(e["start"], focus), end=max(e["end"], focus), focus_time=focus,
                                  pre=cfg["evidence.pre_seconds"], post=cfg["evidence.post_seconds"],
                                  clip_width=cfg["evidence.clip_width"], mask_faces=cfg["privacy.mask_faces"])
    except Exception as exc:
        manifest = dict(files={}, error=str(exc))
    item = e.get("item")
    return incidents.create(
        incident_id=iid, analysis_id=analysis_id, source=source, origin="video", video_time=focus,
        start_time=e["start"], end_time=e["end"], interpretation=e["interpretation"] or "unclear",
        confidence=e["probability"], action_score=e["window_score"], item=item, box=(located or {}).get("box"),
        frame_size=[tl.width, tl.height], status="pending" if e["verdict"] == "littering_candidate" else "uncertain",
        mode=mode, evidence=manifest,
        details=dict(verdict=e["verdict"], peak_time=e["peak_time"], locator=located and {k: located.get(k) for k in ("score", "features", "first_seen", "last_seen", "owner", "drop")},
                     kind=e.get("kind"), item_source=(item or {}).get("source"),
                     trajectory=(located or {}).get("trajectory"), video_level=e.get("video_level", False)))
