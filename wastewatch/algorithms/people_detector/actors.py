"""People and vehicles in every frame (YOLOv8n COCO) with short-lived IDs inside one clip.

Two trackers (WASTEWATCH_TRACKER or the `tracker` argument):
* "iou" (default): batched detection, then IDs from frame-to-frame overlap and position (assign_ids);
* "bytetrack": Ultralytics ByteTrack (artifacts/bytetrack.yaml), frame by frame, which also uses boxes from
  0.05 to 0.10 to continue existing tracks. Measured against "iou" in reports/tracker_compare.json.
Neither uses appearance or identity: IDs mean nothing outside the clip.
"""
from __future__ import annotations

from pathlib import Path

import os
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from wastewatch import config

MODEL_PATH = Path(__file__).resolve().parent / "actors_yolov8n.pt"   # YOLOv8n COCO weights (official Ultralytics)
BYTETRACK_CFG = Path(__file__).resolve().parent / "bytetrack.yaml"
TRACKERS = ("iou", "bytetrack")
TRACKER = os.environ.get("WASTEWATCH_TRACKER", "iou")
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
_LOCK = threading.Lock()


@dataclass
class ActorFrame:
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))   # work pixels
    ids: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    classes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))


_MODEL = None
_TRACK_MODEL = None        # separate instance: tracking registers callbacks that must not affect plain detection


def _track_model():
    global _TRACK_MODEL
    if _TRACK_MODEL is None:
        from ultralytics import YOLO
        _TRACK_MODEL = YOLO(str(MODEL_PATH))
    return _TRACK_MODEL


def _model():
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        _MODEL = YOLO(str(MODEL_PATH))
    return _MODEL


PERSON_CONF = 0.10   # measured (reports/person_detector_check.json + 640 px re-check): at 0.25 / 640 px half of the
VEHICLE_CONF = 0.25  # validation dumping videos had no person detected around the event; at 0.10 / 1280 px a
IMGSZ = 1280         # quarter. Most extra boxes are real (seated, distant, blurred people); static false ones
                     # (posters, lamp posts) cannot "walk away", so they never make a drop.


def track(frames: list[np.ndarray], conf: float | None = None, batch: int = 16, max_gap: int = 8,
          tracker: str | None = None) -> list[ActorFrame]:
    """Detect actors in every frame and give them IDs inside this clip.
    People are kept from PERSON_CONF, vehicles from VEHICLE_CONF (or both from `conf` when given)."""
    p_conf, v_conf = (conf, conf) if conf is not None else (PERSON_CONF, VEHICLE_CONF)
    tracker = tracker or TRACKER
    if tracker not in TRACKERS:
        raise ValueError(f"tracker must be one of {TRACKERS}")
    if tracker == "bytetrack":
        return _bytetrack(frames, p_conf, v_conf)
    out = []
    with _LOCK:
        for i in range(0, len(frames), batch):
            for r in _model().predict(frames[i:i + batch], classes=list(CLASSES), conf=min(p_conf, v_conf), imgsz=IMGSZ,
                                      device=config.device(), verbose=False):
                b = r.boxes
                if b is None or len(b) == 0:
                    out.append(ActorFrame())
                    continue
                cls = b.cls.cpu().numpy().astype(np.int64)
                sc = b.conf.cpu().numpy()
                keep = np.where(cls == 0, sc >= p_conf, sc >= v_conf)
                out.append(ActorFrame(b.xyxy.cpu().numpy().astype(np.float32)[keep], -np.ones(int(keep.sum()), np.int64),
                                      cls[keep]))
    return assign_ids(out, max_gap)


def _bytetrack(frames: list[np.ndarray], p_conf: float, v_conf: float) -> list[ActorFrame]:
    """Frame-by-frame ByteTrack. The first frame starts a fresh tracker, so IDs never carry over between clips."""
    out = []
    with _LOCK:
        model = _track_model()
        for k, frame in enumerate(frames):
            r = model.track(frame, persist=k > 0, tracker=str(BYTETRACK_CFG), classes=list(CLASSES),
                            conf=min(0.05, p_conf, v_conf), imgsz=IMGSZ, device=config.device(), verbose=False)[0]
            b = r.boxes
            if b is None or len(b) == 0 or b.id is None:
                out.append(ActorFrame())
                continue
            cls = b.cls.cpu().numpy().astype(np.int64)
            sc = b.conf.cpu().numpy()
            # vehicles keep their own threshold; people below PERSON_CONF stay only as continued tracks
            keep = np.where(cls == 0, True, sc >= v_conf)
            out.append(ActorFrame(b.xyxy.cpu().numpy().astype(np.float32)[keep],
                                  b.id.cpu().numpy().astype(np.int64)[keep], cls[keep]))
    return out


def assign_ids(out: list[ActorFrame], max_gap: int = 8) -> list[ActorFrame]:
    """Short-lived IDs inside ONE analysed clip, from box overlap and position only (no appearance, no face):
    an actor keeps its ID through a gap of up to `max_gap` frames (brief occlusion, a missed detection), so the
    person who put an object down is still the same actor when they walk away. IDs mean nothing outside the clip."""
    from algorithms.common.geometry import iou
    live: dict[int, tuple[int, np.ndarray, int]] = {}   # id -> (last frame, box, class)
    next_id = 0
    for k, a in enumerate(out):
        live = {i: t for i, t in live.items() if k - t[0] <= max_gap}
        pairs = []
        for j, box in enumerate(a.boxes):
            for i, (lk, pb, pc) in live.items():
                if pc != a.classes[j]:
                    continue
                ov = iou(box, pb)
                size = max(float(box[3] - box[1]), float(pb[3] - pb[1]), 1.0)
                dist = float(np.hypot((box[0] + box[2] - pb[0] - pb[2]) / 2, (box[1] + box[3] - pb[1] - pb[3]) / 2)) / size
                if ov >= 0.3 or dist < 0.5:
                    pairs.append((ov + 0.5 - min(dist, 0.5) - 0.02 * (k - lk), j, i))
        used_j, used_i = set(), set()
        for _, j, i in sorted(pairs, reverse=True):
            if j in used_j or i in used_i:
                continue
            a.ids[j] = i
            used_j.add(j)
            used_i.add(i)
        for j in range(len(a.boxes)):
            if j not in used_j:
                a.ids[j] = next_id
                next_id += 1
        for j, box in enumerate(a.boxes):
            live[int(a.ids[j])] = (k, box, int(a.classes[j]))
    return out


MOVER = 99   # a moving region no detector named: very often a person the detector misses (blurred, small, dark)


def add_movers(frames: list[np.ndarray], actor_frames: list[ActorFrame], content=None, step: int = 2,
               min_frac: float = 0.002, max_frac: float = 0.25, min_len: int = 8) -> list[ActorFrame]:
    """Add regions that MOVE ACROSS the scene, but that no detector found, as actors of class MOVER.
    Frame differencing over `step` frames finds motion; regions linked over time count only when they travel
    (net displacement of at least their own size, seen for 0.8 s or more), so swaying trees and flicker stay out. No identity is
    attached: a mover is just "something moving here", used to anchor dropped objects and to mask heads."""
    from algorithms.common.geometry import inside_fraction, iou
    from algorithms.locator import tracks as T
    if len(frames) < step + 2:
        return actor_frames
    h, w = frames[0].shape[:2]
    cx1, cy1, cx2, cy2 = content or (0, 0, w, h)
    content_area = max(1, (cx2 - cx1) * (cy2 - cy1))
    grays = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0) for f in frames]
    per_frame = []
    for k in range(len(frames)):
        d = cv2.absdiff(grays[k], grays[k - step] if k >= step else grays[k + step]) > 20
        d[:cy1], d[cy2:], d[:, :cx1], d[:, cx2:] = False, False, False, False
        if d.mean() > 0.3:            # camera moved or lighting jumped
            per_frame.append([])
            continue
        m = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(m)
        obs = []
        for x, y, bw, bh, area in stats[1:n]:
            if not (min_frac * content_area <= bw * bh <= max_frac * content_area):
                continue
            box = [float(x), float(y), float(x + bw), float(y + bh)]
            if any(inside_fraction(box, b) > 0.5 or iou(box, b) > 0.3 for b in actor_frames[k].boxes):
                continue
            obs.append(T.Observation(k, float(k), box, "blob"))
        per_frame.append(obs)
    for tr in T.link(per_frame, max_gap=3, min_iou=0.1):
        if len(tr.obs) < min_len:
            continue
        c = np.array([[(o.box[0] + o.box[2]) / 2, (o.box[1] + o.box[3]) / 2] for o in tr.obs])
        size = float(np.median([max(o.box[2] - o.box[0], o.box[3] - o.box[1]) for o in tr.obs]))
        if np.linalg.norm(np.median(c[-3:], axis=0) - np.median(c[:3], axis=0)) < 1.0 * size:
            continue
        for o in tr.obs:
            a = actor_frames[o.k]
            a.boxes = np.vstack([a.boxes, np.array([o.box], np.float32)])
            a.ids = np.append(a.ids, 100000 + tr.tid)
            a.classes = np.append(a.classes, MOVER)
    return actor_frames


def masks(actor_frames: list[ActorFrame], shape: tuple[int, int], pad: int = 6) -> np.ndarray:
    """Boolean [N, H, W]: pixel covered by an actor box (padded)."""
    h, w = shape
    out = np.zeros((len(actor_frames), h, w), dtype=bool)
    for k, a in enumerate(actor_frames):
        for x1, y1, x2, y2 in a.boxes:
            out[k, max(0, int(y1) - pad):min(h, int(y2) + pad), max(0, int(x1) - pad):min(w, int(x2) + pad)] = True
    return out
