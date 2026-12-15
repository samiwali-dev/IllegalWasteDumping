"""Evidence package for one incident (all images and the clip are privacy-masked when enabled).

data/incidents/<incident_id>/
  snapshot.jpg      full-resolution frame where the object is first seen alone
  annotated.jpg     snapshot + object box + circle + trajectory
  crop.jpg          the object with context
  trajectory.jpg    first analysed frame (dimmed) with the object's path from first to last sighting
  clip.webm         pre-event .. post-event at 10 fps (VP8; mp4v .mp4 if WebM is unavailable), object box drawn
  manifest.json     what was generated, from which video span, with which settings
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from wastewatch import config, video as V
from wastewatch.engine import privacy

CLIP_FPS = 10.0
RED = (40, 40, 230)


class MaskingUnavailable(RuntimeError):
    """The person detector failed, so heads cannot be masked: evidence is NOT written (fail closed)."""


def _persons(frames):
    """Boxes to mask per frame: detected people plus moving figures no detector named (often blurred, small or
    dark people; found only with several consecutive frames). Raises MaskingUnavailable if the detector fails:
    there is no other masking layer, so writing the images would store unmasked faces."""
    try:
        from algorithms.people_detector import actors
        found = actors.track(frames, tracker="iou")   # plain per-frame detection: masking wants every box
        if len(frames) > 4:
            found = actors.add_movers(frames, found)
        return [[b for b, c in zip(a.boxes, a.classes) if int(c) in (0, actors.MOVER)] for a in found]
    except Exception as exc:
        raise MaskingUnavailable(f"person detector unavailable ({type(exc).__name__}); evidence not stored") from exc


def _from_clip(persons, times, scale, t, tol=0.25):
    """Boxes found in the clip frame nearest to `t` (incl. moving figures, which a single still cannot reveal),
    converted from clip pixels to source pixels."""
    if not len(times):
        return []
    k = int(np.argmin(np.abs(np.asarray(times) - t)))
    if abs(float(times[k]) - t) > tol:
        return []
    return [[v / scale for v in b] for b in persons[k]]


def _box_at(trajectory, t, tol=0.35):
    if not trajectory:
        return None
    best = min(trajectory, key=lambda r: abs(r[0] - t))
    return best[1] if abs(best[0] - t) <= tol else None


def _writer(path_base: Path, size):
    for fourcc, ext in (("VP80", ".webm"), ("mp4v", ".mp4")):
        path = path_base.with_suffix(ext)
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), CLIP_FPS, size)
        if w.isOpened():
            return w, path
        w.release()
    raise RuntimeError("No video encoder available for evidence clips")


def _draw_track(img, trajectory, scale=1.0, upto=None, color=(0, 200, 255)):
    pts = [((b[0] + b[2]) / 2 * scale, (b[1] + b[3]) / 2 * scale) for t, b in trajectory if upto is None or t <= upto]
    if len(pts) >= 2:
        cv2.polylines(img, [np.int32(pts)], False, color, max(2, img.shape[1] // 500), cv2.LINE_AA)
    if pts:
        cv2.circle(img, tuple(np.int32(pts[0])), max(4, img.shape[1] // 250), (0, 220, 0), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.int32(pts[-1])), max(4, img.shape[1] // 250), RED, -1, cv2.LINE_AA)


def build(incident_id: str, video_path, located: dict | None, start: float, end: float, focus_time: float,
          pre: float = 4.0, post: float = 4.0, clip_width: int = 854, mask_faces: bool = True) -> dict:
    folder = config.INCIDENTS / incident_id
    folder.mkdir(parents=True, exist_ok=True)
    info = V.info(video_path)
    trajectory = (located or {}).get("trajectory") or []
    box = (located or {}).get("box")
    evidence_t = (located or {}).get("evidence_time", focus_time)
    t0, t1 = max(0.0, start - pre), min(info.duration or end + post, end + post)
    files, masked_regions = {}, 0
    try:
        return _build(folder, video_path, info, trajectory, box, evidence_t, t0, t1, files, focus_time, pre, post,
                      clip_width, mask_faces)
    except MaskingUnavailable as exc:
        for f in folder.iterdir():          # nothing half-written and unmasked stays behind
            f.unlink(missing_ok=True)
        manifest = dict(incident_id=incident_id, files={}, error=str(exc), privacy_masking=False, masked_regions=0,
                        engine_version=config.ENGINE_VERSION)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        return manifest


def _build(folder, video_path, info, trajectory, box, evidence_t, t0, t1, files, focus_time, pre, post, clip_width,
           mask_faces):
    incident_id, masked_regions = folder.name, 0
    persons, times, scale = [], [], 1.0
    # ---- clip
    frames, times, scale = V.sample(video_path, CLIP_FPS, width=min(clip_width, info.width or clip_width), start=t0, end=t1)
    if frames:
        persons = _persons(frames) if mask_faces else [[] for _ in frames]
        h, w = frames[0].shape[:2]
        writer, clip_path = _writer(folder / "clip", (w, h))
        try:
            for frame, t, people in zip(frames, times, persons):
                out = frame
                if mask_faces:
                    out, n = privacy.mask(frame, people)
                    masked_regions += n
                b = _box_at(trajectory, t)
                if b is not None:
                    x1, y1, x2, y2 = (int(round(v * scale)) for v in b)
                    cv2.rectangle(out, (x1, y1), (x2, y2), RED, 2, cv2.LINE_AA)
                _draw_track(out, trajectory, scale, upto=t)
                cv2.putText(out, f"{t:6.1f} s", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(out)
        finally:
            writer.release()
        files["clip"] = clip_path.name

    # ---- full-resolution stills
    still = V.frames_at(video_path, [evidence_t])[0]
    if still is not None:
        people = (_persons([still])[0] + _from_clip(persons, times, scale, evidence_t)) if mask_faces else []
        if mask_faces:
            still, n = privacy.mask(still, people)
            masked_regions += n
        cv2.imwrite(str(folder / "snapshot.jpg"), still, [cv2.IMWRITE_JPEG_QUALITY, 90])
        files["snapshot"] = "snapshot.jpg"
        annotated = still.copy()
        if box:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            r = int(min(max(x2 - x1, y2 - y1) * 0.9 + 18, 0.15 * annotated.shape[1]))
            cv2.circle(annotated, ((x1 + x2) // 2, (y1 + y2) // 2), r, RED, max(3, annotated.shape[1] // 400), cv2.LINE_AA)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), RED, 2)
            pad = int(max(40, 0.6 * max(x2 - x1, y2 - y1)))
            crop = still[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
            if crop.size:
                cv2.imwrite(str(folder / "crop.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                files["crop"] = "crop.jpg"
        _draw_track(annotated, trajectory)
        cv2.imwrite(str(folder / "annotated.jpg"), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        files["annotated"] = "annotated.jpg"
        if trajectory:
            base = V.frames_at(video_path, [trajectory[0][0]])[0]
            if base is not None:
                if mask_faces:
                    base, _ = privacy.mask(base, _persons([base])[0] + _from_clip(persons, times, scale, trajectory[0][0]))
                dim = cv2.addWeighted(base, 0.55, np.zeros_like(base), 0.45, 0)
                _draw_track(dim, trajectory)
                cv2.imwrite(str(folder / "trajectory.jpg"), dim, [cv2.IMWRITE_JPEG_QUALITY, 88])
                files["trajectory"] = "trajectory.jpg"

    manifest = dict(incident_id=incident_id, files=files, span=[round(t0, 2), round(t1, 2)], focus_time=round(focus_time, 2),
                    evidence_time=round(float(evidence_t), 2), pre_seconds=pre, post_seconds=post, clip_fps=CLIP_FPS,
                    privacy_masking=bool(mask_faces), masked_regions=masked_regions, engine_version=config.ENGINE_VERSION)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def build_from_frames(incident_id: str, frames: list, times, scale: float, located: dict | None, focus_time: float,
                      mask_faces: bool = True) -> dict:
    """Evidence from a live session's rolling buffer (work-resolution frames; boxes in source pixels)."""
    folder = config.INCIDENTS / incident_id
    folder.mkdir(parents=True, exist_ok=True)
    times = np.asarray(times, dtype=float)
    trajectory = (located or {}).get("trajectory") or []
    files, masked_regions = {}, 0
    try:
        persons = _persons(frames) if mask_faces else [[] for _ in frames]
    except MaskingUnavailable as exc:
        manifest = dict(incident_id=incident_id, files={}, error=str(exc), privacy_masking=False, masked_regions=0,
                        engine_version=config.ENGINE_VERSION)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        return manifest
    h, w = frames[0].shape[:2]
    writer, clip_path = _writer(folder / "clip", (w, h))
    masked = []
    try:
        for frame, t, people in zip(frames, times, persons):
            out = frame.copy()
            if mask_faces:
                out, n = privacy.mask(frame, people)
                masked_regions += n
            masked.append(out)
            b = _box_at(trajectory, t)
            drawn = out.copy()
            if b is not None:
                x1, y1, x2, y2 = (int(round(v * scale)) for v in b)
                cv2.rectangle(drawn, (x1, y1), (x2, y2), RED, 2, cv2.LINE_AA)
            _draw_track(drawn, trajectory, scale, upto=t)
            writer.write(drawn)
    finally:
        writer.release()
    files["clip"] = clip_path.name
    evidence_t = (located or {}).get("evidence_time", focus_time)
    k = int(np.argmin(np.abs(times - evidence_t)))
    snap = masked[k]
    cv2.imwrite(str(folder / "snapshot.jpg"), snap, [cv2.IMWRITE_JPEG_QUALITY, 90])
    files["snapshot"] = "snapshot.jpg"
    annotated = snap.copy()
    if located and located.get("box"):
        x1, y1, x2, y2 = (int(round(v * scale)) for v in located["box"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), RED, 2)
        pad = int(max(30, 0.6 * max(x2 - x1, y2 - y1)))
        crop = snap[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        if crop.size:
            cv2.imwrite(str(folder / "crop.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            files["crop"] = "crop.jpg"
    _draw_track(annotated, trajectory, scale)
    cv2.imwrite(str(folder / "annotated.jpg"), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    files["annotated"] = "annotated.jpg"
    manifest = dict(incident_id=incident_id, files=files, span=[round(float(times[0]), 2), round(float(times[-1]), 2)],
                    focus_time=round(float(focus_time), 2), evidence_time=round(float(evidence_t), 2), clip_fps=CLIP_FPS,
                    source="live buffer (work resolution)", privacy_masking=bool(mask_faces), masked_regions=masked_regions,
                    engine_version=config.ENGINE_VERSION)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest
