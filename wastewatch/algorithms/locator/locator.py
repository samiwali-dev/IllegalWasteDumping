"""Release locator: WHERE the dumped object is and WHEN it was released.

1. Decode at 10 fps (work width 640). Find the actors: people and vehicles (YOLOv8n COCO) and "movers"
   (regions travelling across the scene that no detector named, often blurred or small people), with short
   IDs that live only inside this clip (no appearance features, no identity).
2. Build an actor-free background of the early scene; per frame find new regions ("blobs") and
   waste-detector boxes; link them into object tracks.
3. Every object track gets an OWNER: the actor it was touching when it first appeared (distance measured in
   that actor's height). A DROP is an owned object that stays still while its owner moves away from it.
4. Tracks are scored with interpretable features (FEATURES): a logistic model trained on the user's labelled
   fit videos when available (artifacts/locator.json), otherwise fixed default weights. Owned objects always
   rank before objects nobody was near.
5. The best track gives the object box, the release time (last contact with its owner), an evidence frame,
   the owner type and a rule-based kind: littering (small item from a person) or dumping (bulky load,
   several items, or from a vehicle).
"""
from __future__ import annotations

from pathlib import Path

import json
from dataclasses import dataclass

import cv2
import numpy as np

from wastewatch import config, video as V
from algorithms.people_detector import actors as A
from algorithms.locator import tracks as T
from algorithms.common.geometry import gap, inside_fraction, iou

WORK_FPS = 10.0
WORK_WIDTH = 640
MODEL_PATH = Path(__file__).resolve().parent / "locator.json"

FEATURES = [
    "near_birth",        # 1 when a person touched the object when it first appeared; distance is measured in
                         # that actor's own height (a far, small person is near only to what is right next to it);
                         # a vehicle counts for at most VEHICLE_FACTOR
    "actor_left",        # the actor moved away after the object appeared (object left behind)
    "static",            # object did not move after appearing (1 = still)
    "persist",           # fraction of the remaining clip the object stays visible
    "late_birth",        # appeared after the first second (not part of the opening scene)
    "inside_actor",      # fraction of sightings mostly inside an actor box (negative)
    "flat",              # privacy-mosaic flatness of the region (negative)
    "item_conf",         # best waste-detector confidence on the track (0 if none)
    "change",            # colour change vs background (normalised)
    "peak_close",        # appeared close to the window model's dumping time
    "log_area",          # object size (log fraction of frame)
]
DEFAULT_WEIGHTS = dict(bias=-3.0, near_birth=2.5, actor_left=1.0, static=1.0, persist=1.5, late_birth=1.0,
                       inside_actor=-2.5, flat=-3.0, item_conf=1.5, change=0.8, peak_close=2.0, log_area=0.2)
PERSON = 0
MOVER_FACTOR = 0.8       # unnamed moving region: often a person the detector missed
VEHICLE_FACTOR = 0.6     # a car or truck can be the source (thrown from a window, unloaded from a boot), but less
                         # often than a person, and its large box is "near" to much of the scene
NEAR_SCALE = 0.35        # nearness = exp(-gap / (NEAR_SCALE * actor height))
CONTACT = 0.15           # gap below 0.15 actor heights counts as touching


@dataclass
class Scene:
    frames: list[np.ndarray]
    times: np.ndarray
    scale: float                  # source px -> work px
    actors: list[A.ActorFrame]
    tracks: list[T.Track]
    width: int
    height: int
    camera_moved: np.ndarray | None = None   # per frame: camera shook or panned (no candidates there)


def build_scene(path, detect_items: bool = True, around: float | None = None,
                before_s: float = 12.0, after_s: float = 15.0, skip_shaky: bool = False) -> Scene:
    """`around`: analyse only [around - before_s, around + after_s] seconds (the estimated release time)."""
    if around is not None:
        frames, times, scale = V.sample(path, WORK_FPS, width=WORK_WIDTH, start=max(0.0, around - before_s),
                                        end=around + after_s)
    else:
        frames, times, scale = V.sample(path, WORK_FPS, width=WORK_WIDTH)
    if around is not None:
        keep = [i for i, t in enumerate(times) if around - before_s <= t <= around + after_s]
        if len(keep) >= 6:
            frames, times = [frames[i] for i in keep], times[keep]
    return scene_from_frames(frames, times, scale, detect_items, skip_shaky)


def scene_from_frames(frames: list[np.ndarray], times: np.ndarray, scale: float = 1.0,
                      detect_items: bool = True, skip_shaky: bool = False) -> Scene:
    """Build the scene from already decoded work-resolution BGR frames (also used by live mode)."""
    times = np.asarray(times, dtype=np.float64)
    if len(frames) < 6:
        raise ValueError("Video too short")
    h, w = frames[0].shape[:2]
    fps = _fps(times)
    content = V.content_box(frames[0], frames[-1])
    actor_frames = A.add_movers(frames, A.track(frames, max_gap=max(2, round(0.8 * fps))), content,
                                min_len=max(3, round(0.8 * fps)))
    shaky = camera_moved(frames)
    moved = shaky.copy()
    if not skip_shaky:            # default: measured to remove more real drops than false alarms (see is_drop)
        shaky[:] = False
    covered = A.masks(actor_frames, (h, w))
    bg, valid = T.background(frames, covered, early_seconds=1.5, times=times)
    per_frame = []
    items = {}
    if detect_items:
        from algorithms.waste_detector import waste
        ks = list(range(0, len(frames), 2))
        items = dict(zip(ks, waste.detect_batch([frames[k] for k in ks], confidence=0.2)))
    for k, frame in enumerate(frames):
        found, unusable = T.blobs(bg, valid, frame, actor_frames[k], content)
        blob_obs = [T.Observation(k, float(times[k]), box, "blob", change=c) for box, c in found]
        item_obs = [T.Observation(k, float(times[k]), r["bbox_xyxy"], "item", item=r) for r in items.get(k, [])
                    if not any(inside_fraction(r["bbox_xyxy"], a) > 0.85 for a in actor_frames[k].boxes)]
        per_frame.append([] if unusable or shaky[k] else T.merge_sources(blob_obs, item_obs))
    # The settled end of a drifting region (people the detector missed + what they carried) is a track of its own
    # (reports/settled_split.json: drop rule F1 0.644 -> 0.667, release median error 1.74 -> 1.43 s, validation).
    tracks = T.split_settled(T.link(per_frame, max_gap=max(3, round(1.2 * fps))), min_seconds=1.0)
    scene = Scene(frames, times, scale, actor_frames, tracks, w, h)
    scene.camera_moved = moved
    return scene


def _fps(times) -> float:
    d = np.diff(np.asarray(times, dtype=np.float64))
    d = d[d > 0]
    return float(np.clip(1.0 / np.median(d), 1.0, 60.0)) if len(d) else WORK_FPS


def n_frames(scene: "Scene", seconds: float) -> int:
    """Number of frames spanning `seconds` in this scene (scenes run at ~10 fps offline, ~8 fps live)."""
    return max(1, int(round(seconds * _fps(scene.times))))


def camera_moved(frames: list[np.ndarray], limit_px: float = 1.0) -> np.ndarray:
    """Per frame: True when the picture is shifted against the first frame by more than `limit_px` at 160 px
    width (~4 px at work width). A shaking or panning camera makes the whole scene "new" against the background,
    so those frames give no object candidates."""
    def small(f):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (160, max(8, round(g.shape[0] * 160 / g.shape[1])))).astype(np.float32)
    ref = small(frames[0])
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    out = np.zeros(len(frames), bool)
    for k in range(1, len(frames)):
        (dx, dy), _ = cv2.phaseCorrelate(ref, small(frames[k]), win)
        out[k] = float(np.hypot(dx, dy)) > limit_px
    return out


def rel_gaps(box, actor: A.ActorFrame) -> list[tuple[float, int]]:
    """(gap / actor height, class) for every actor in the frame. Scale-aware: a gap of 20 px is touching a
    near person 400 px tall but far from a distant person 30 px tall."""
    return [(gap(box, [b]) / max(float(b[3] - b[1]), 8.0), int(c)) for b, c in zip(actor.boxes, actor.classes)]


def _factor(cls: int) -> float:
    return 1.0 if cls == PERSON else MOVER_FACTOR if cls == A.MOVER else VEHICLE_FACTOR


def owner_kind(cls: int | None) -> str | None:
    return None if cls is None else "person" if cls == PERSON else "moving" if cls == A.MOVER else "vehicle"


def nearness(box, actor: A.ActorFrame) -> float:
    """1 = touching a person, ~0.24 at half a body height, ~0.06 at one; movers and vehicles count less."""
    return max((float(np.exp(-g / NEAR_SCALE)) * _factor(c) for g, c in rel_gaps(box, actor)), default=0.0)


def _near_one(box, actor_box, cls) -> float:
    g = gap(box, [actor_box]) / max(float(actor_box[3] - actor_box[1]), 8.0)
    return float(np.exp(-g / NEAR_SCALE)) * _factor(cls)


def owner(scene: "Scene", track: T.Track) -> dict | None:
    """The actor the object came from: the one nearest to it (in its own height) during the 1.5 s before and
    just after it first appeared. An object dropped at someone's feet hides inside their box until they step
    away, hence the look-back. Returns dict(id, cls, nearness, k, box) or None when no actor was there."""
    first, best = track.first, None
    for k in range(max(0, first.k - n_frames(scene, 1.5)), min(len(scene.times), first.k + n_frames(scene, 0.3))):
        a = scene.actors[k]
        for b, i, c in zip(a.boxes, a.ids, a.classes):
            n = _near_one(first.box, b, int(c))
            if best is None or n > best["nearness"] + 1e-9 or (abs(n - best["nearness"]) <= 1e-9 and k > best["k"]):
                best = dict(id=int(i), cls=int(c), nearness=n, k=k, box=[float(v) for v in b])
    return best if best and best["nearness"] > 0.01 else None


def _owner_box(scene: "Scene", k: int, owner_id: int):
    a = scene.actors[k]
    hit = np.flatnonzero(a.ids == owner_id)
    return a.boxes[hit[0]] if len(hit) else None


def touching(box, actor: A.ActorFrame, limit: float = CONTACT) -> bool:
    return any(g <= limit for g, _ in rel_gaps(box, actor))


def _flatness(frame, box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    r = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.int16)
    if r.shape[0] < 3 or r.shape[1] < 3:
        return 0.0
    dx, dy = np.abs(np.diff(r, axis=1))[:-1, :], np.abs(np.diff(r, axis=0))[:, :-1]
    return float(np.mean((dx <= 1) & (dy <= 1)))


def track_features(scene: Scene, track: T.Track, peak_time: float | None) -> dict:
    w, times, duration = scene.width, scene.times, float(scene.times[-1])
    start = float(scene.times[0])
    first, obs = track.first, track.obs
    own = owner(scene, track)
    n_birth = own["nearness"] if own else 0.0
    if own:   # did THE OWNER move away (or leave the picture)? Other people passing by do not count.
        later = []
        for o in obs[len(obs) // 2:]:
            b = _owner_box(scene, o.k, own["id"])
            later.append(0.0 if b is None else _near_one(o.box, b, own["cls"]))
        n_late = float(np.median(later)) if later else n_birth
    else:
        n_late = 0.0
    centres = np.array([[(o.box[0] + o.box[2]) / 2, (o.box[1] + o.box[3]) / 2] for o in obs])
    settled = centres[len(centres) // 3:] if len(centres) > 3 else centres
    motion = float(np.linalg.norm(settled.std(axis=0))) / w if len(settled) > 1 else 0.0
    remaining = max(0.5, duration - first.t)
    seen_span = obs[-1].t - first.t
    inside = np.mean([any(inside_fraction(o.box, a) > 0.6 for a in scene.actors[o.k].boxes) for o in obs])
    best = max(obs, key=lambda o: (o.item or {}).get("confidence", 0) + o.change / 1000)
    area = (best.box[2] - best.box[0]) * (best.box[3] - best.box[1]) / (w * scene.height)
    changes = [o.change for o in obs if o.source == "blob"]
    return dict(
        near_birth=float(n_birth),
        actor_left=float(np.clip((n_birth - n_late) / 0.5, 0, 1)),
        static=float(np.exp(-motion / 0.02)),
        persist=float(np.clip(seen_span / remaining, 0, 1)) * min(1.0, len(obs) / 8),
        late_birth=float(first.t > start + 1.0),
        inside_actor=float(inside),
        flat=_flatness(scene.frames[best.k], best.box),
        item_conf=float(max((o.item or {}).get("confidence", 0) for o in obs)),
        change=float(np.clip(np.median(changes) / 80, 0, 1)) if changes else 0.0,
        peak_close=float(np.exp(-abs(first.t - peak_time) / 2.5)) if peak_time is not None else 0.5,
        log_area=float(np.log10(max(area, 1e-5)) + 5) / 4,
    )


def _weights():
    if MODEL_PATH.is_file():
        return json.loads(MODEL_PATH.read_text(encoding="utf-8"))["weights"], "trained_on_labels"
    return DEFAULT_WEIGHTS, "default_weights"


def score(features: dict, weights: dict) -> float:
    z = weights["bias"] + sum(weights[k] * features[k] for k in FEATURES)
    return float(1 / (1 + np.exp(-z)))


def release_and_evidence(scene: Scene, track: T.Track) -> tuple[float, float, int]:
    """Release = last actor contact around the object's first sighting; evidence = first frame after it
    where the object is visible and no actor touches it."""
    first = track.first
    own = owner(scene, track)
    def in_contact(k):
        if own is None:
            return touching(first.box, scene.actors[k])
        b = _owner_box(scene, k, own["id"])
        return b is not None and gap(first.box, [b]) / max(float(b[3] - b[1]), 8.0) <= CONTACT
    contact = [k for k in range(max(0, first.k - n_frames(scene, 2.0)), min(len(scene.times), first.k + n_frames(scene, 1.0)))
               if in_contact(k)]
    release_k = contact[-1] if contact else first.k
    after = [o for o in track.obs if o.k >= release_k] or [track.obs[-1]]
    evidence = next((o for o in after if not touching(o.box, scene.actors[o.k], 0.1)), after[-1])
    return float(scene.times[release_k]), float(evidence.t), evidence.k


BULKY_ITEMS = {"garbage_bag", "cardboard", "zamzam_container", "textile"}


MIN_ALONE_S = 2.0        # a drop must be seen on its own for at least this long after the owner's last contact
GHOST_IOU = 0.4          # an object box this similar to a nearby actor box is the actor itself (a missed detection)


def is_drop(f: dict, scene: "Scene | None" = None, track: T.Track | None = None) -> bool:
    """Rule: an owned object that appeared after the opening second, stays still, and stays on its own after
    its owner moved away (MIN_ALONE_S, or until the clip ends if it ends sooner; needs the scene).
    Measured on the 80 validation videos (reports/drop_detector.json, variants): the silhouette (is_ghost) and
    camera-shake checks each removed more real drops than false alarms, so they are not part of the rule."""
    if not (f["near_birth"] >= 0.5 and f["actor_left"] >= 0.5 and f["static"] >= 0.5 and f["persist"] >= 0.3
            and f["inside_actor"] < 0.5 and f["late_birth"] >= 1):
        return False
    if scene is None or track is None:
        return True
    return alone_long_enough(scene, track)


def alone_long_enough(scene: "Scene", track: T.Track) -> bool:
    """Seen on its own for MIN_ALONE_S after the owner's last contact, or, when the clip ends sooner, until
    (almost) the end of the clip: a recording that stops 1 s after a dumping must not hide it."""
    release, _, _ = release_and_evidence(scene, track)
    remaining = float(scene.times[-1]) - release
    need = min(MIN_ALONE_S, max(0.0, remaining - 0.3))
    return track.last.t - release >= need


def is_ghost(scene: "Scene", track: T.Track) -> bool:
    """True when the track looks like an actor's own silhouette: its box overlaps an actor box seen at the same
    place within 1.5 s by IoU >= GHOST_IOU. A dropped item is much smaller than the person, so its IoU is low."""
    n = n_frames(scene, 1.5)
    for o in track.obs[:: max(1, len(track.obs) // 10)]:
        for k in range(max(0, o.k - n), min(len(scene.times), o.k + n + 1)):
            if any(iou(o.box, b) >= GHOST_IOU for b in scene.actors[k].boxes):
                return True
    return False


def distinct_drops(scene: "Scene", drops: list[tuple[T.Track, dict]]) -> dict[int, int]:
    """Drops per owner, counting pieces of one object once: tracks born within 1.5 s of each other and closer
    than half the owner's height are the same object split in two (object and shadow, partial occlusion)."""
    kept: dict[int, list[tuple[float, float, float]]] = {}
    for tr, own in drops:
        c = ((tr.first.box[0] + tr.first.box[2]) / 2, (tr.first.box[1] + tr.first.box[3]) / 2)
        h = max(float(own["box"][3] - own["box"][1]), 8.0)
        same = any(abs(tr.first.t - t) <= 1.5 and np.hypot(c[0] - x, c[1] - y) <= 0.5 * h
                   for t, x, y in kept.get(own["id"], []))
        if not same:
            kept.setdefault(own["id"], []).append((tr.first.t, c[0], c[1]))
    return {i: len(v) for i, v in kept.items()}


def drop_kind(scene: Scene, track: T.Track, own: dict | None, item: dict | None, owner_drops: int = 1) -> str | None:
    """Rule-based, not validated: 'dumping' = from a vehicle, a bulky item, a load large next to its owner,
    or several distinct objects left by the same owner; otherwise 'littering' (a small item left by a person)."""
    if own is None:
        return None
    if own["cls"] not in (PERSON, A.MOVER) or owner_drops >= 2:
        return "dumping"
    if item and item.get("item_id") in BULKY_ITEMS:
        return "dumping"
    ob = max(track.obs[:max(3, len(track.obs) // 2)], key=lambda o: (o.box[3] - o.box[1]))
    oh = max(float(own["box"][3] - own["box"][1]), 1.0)
    if own["cls"] == PERSON and (ob.box[3] - ob.box[1]) / oh >= 0.3:
        return "dumping"
    return "littering"


def retrieved(scene: Scene, track: T.Track) -> bool:
    """The object vanished well before the end of the analysed span while an actor was touching it:
    it was most likely picked up again (rule-based; not validated against labels)."""
    last = track.last
    if float(scene.times[-1]) - last.t < 2.0:
        return False
    return any(touching(last.box, scene.actors[k], 0.2)
               for k in range(last.k, min(len(scene.times), last.k + n_frames(scene, 0.6))))


def locate(path=None, peak_time: float | None = None, scene: Scene | None = None, top: int = 3) -> dict:
    """Return dict(method, candidates=[...], best) with boxes in source pixels."""
    scene = scene or build_scene(path, around=peak_time)
    weights, method = _weights()
    rows = []
    for tr in scene.tracks:
        if len(tr.obs) < 3:
            continue
        f = track_features(scene, tr, peak_time)
        rows.append((score(f, weights), tr, f))
    # Objects that came from an actor rank before anything nobody was near (distant changes, flicker), and objects
    # that were picked up again rank after those left behind (reports/settled_split_ranking.json: changed 2 of 40
    # validation dumping videos; vid0290 now gets the dumped bags instead of a street lamp, vid0071 stays wrong).
    gone = {tr.tid: retrieved(scene, tr) for _, tr, _ in rows}
    rows.sort(key=lambda r: (r[2]["near_birth"] < 0.15, gone[r[1].tid], -r[0]))
    drop_rows = [(tr, owner(scene, tr)) for s, tr, f in rows if is_drop(f, scene, tr)]
    per_owner = distinct_drops(scene, drop_rows)
    dropped = {tr.tid for tr, _ in drop_rows}
    candidates = []
    for s, tr, f in rows[:top]:
        own = owner(scene, tr)
        is_d = tr.tid in dropped
        release_t, evidence_t, k = release_and_evidence(scene, tr)
        obs = min(tr.obs, key=lambda o: abs(o.k - k))
        item = max((o.item for o in tr.obs if o.item), key=lambda i: i["confidence"], default=None)
        step = max(1, len(tr.obs) // 60)
        trajectory = [[round(o.t, 2), [round(v / scene.scale, 1) for v in o.box]] for o in tr.obs[::step]]
        candidates.append(dict(score=round(s, 4), features={k2: round(v, 3) for k2, v in f.items()},
                               box=[round(v / scene.scale, 1) for v in obs.box],
                               release_time=round(release_t, 2), evidence_time=round(evidence_t, 2),
                               first_seen=round(tr.first.t, 2), last_seen=round(tr.last.t, 2),
                               scene_start=round(float(scene.times[0]), 2), scene_end=round(float(scene.times[-1]), 2),
                               retrieved=retrieved(scene, tr), trajectory=trajectory,
                               owner=own and dict(kind=owner_kind(own["cls"]), nearness=round(own["nearness"], 3)),
                               drop=is_d,
                               kind=drop_kind(scene, tr, own, item, per_owner.get(own["id"], 1)) if is_d and own else None,
                               item=item and {**item, "bbox_xyxy": [round(v / scene.scale, 1) for v in item["bbox_xyxy"]]}))
    return dict(method=method, candidates=candidates, best=candidates[0] if candidates else None,
                n_tracks=len(scene.tracks))


def candidate_table(scene: Scene, peak_time: float | None):
    """(features matrix, tracks, per-track box at each frame) for training the scorer."""
    rows = [(tr, track_features(scene, tr, peak_time)) for tr in scene.tracks if len(tr.obs) >= 3]
    x = np.array([[f[k] for k in FEATURES] for _, f in rows], dtype=np.float32).reshape(-1, len(FEATURES))
    return x, [tr for tr, _ in rows]
