"""Object tracks for the release locator.

Sources per sampled frame (work resolution, ~10 fps):
* blobs   - regions that differ from a person-free background of the scene
            (no actor ever enters the background, so an object next to a person
            is kept; pre-existing litter is part of the background and never a blob)
* items   - waste-detector boxes (every 2nd frame)
Detections are linked into tracks by overlap, tolerating short gaps (occlusion).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

from algorithms.people_detector.actors import ActorFrame
from algorithms.common.geometry import inside_fraction, iou

COLOUR_THR = 30.0


@dataclass
class Observation:
    k: int                      # frame index
    t: float
    box: list[float]            # work pixels
    source: str                 # "blob" | "item"
    change: float = 0.0         # blob colour change strength
    item: dict | None = None    # waste-detector row


@dataclass
class Track:
    tid: int
    obs: list[Observation] = field(default_factory=list)

    @property
    def last(self) -> Observation:
        return self.obs[-1]

    @property
    def first(self) -> Observation:
        return self.obs[0]


def background(frames: list[np.ndarray], actor_masks: np.ndarray, early_seconds: float, times: np.ndarray):
    """Person-free background of the scene BEFORE things happen.

    Per pixel: median over the early frames (first `early_seconds` of the analysed span) where no actor covers
    it. Pixels covered in all early frames (someone standing there at the start) take the mean of their FIRST
    few actor-free frames later on, not the whole-clip median: an object dropped where a person stood and left
    there would otherwise dominate the median and become part of the background, so it could never be found.
    Returns (background float32 HxWx3, valid bool HxW).
    """
    times = np.asarray(times, dtype=np.float64)
    rel = times - times[0]
    early_idx = np.where(rel <= max(early_seconds, rel[min(len(rel) - 1, 5)]))[0]
    early_idx = early_idx[np.linspace(0, len(early_idx) - 1, min(len(early_idx), 25)).round().astype(int)]

    s = np.stack([frames[i] for i in early_idx]).astype(np.float32)
    s[actor_masks[early_idx]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bg = np.nanmedian(s, axis=0)
    del s
    holes = np.isnan(bg).any(axis=2)
    if holes.any():
        acc = np.zeros(bg.shape, np.float32)
        count = np.zeros(holes.shape, np.int32)
        for k in range(int(early_idx[-1]) + 1, len(frames)):
            take = holes & ~actor_masks[k] & (count < 3)
            if take.any():
                acc[take] += frames[k][take]
                count[take] += 1
        filled = count > 0
        bg[filled] = acc[filled] / count[filled][:, None]
    valid = ~np.isnan(bg).any(axis=2)
    return np.nan_to_num(bg), valid


def change_map(bg: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Per-pixel colour change, compensated for global exposure shifts."""
    f = frame.astype(np.float32)
    delta = np.median((f - bg).reshape(-1, 3), axis=0)
    return np.abs(f - bg - delta).max(axis=2)


def blobs(bg, valid, frame, actor: ActorFrame, content, min_frac=0.0003, max_frac=0.05):
    """New regions in one frame, excluding those that are part of an actor."""
    h, w = frame.shape[:2]
    change = change_map(bg, frame)
    mask = (change > COLOUR_THR) & valid
    cx1, cy1, cx2, cy2 = content
    outside = np.ones_like(mask)
    outside[cy1:cy2, cx1:cx2] = False
    mask[outside] = False
    content_area = max(1, (cx2 - cx1) * (cy2 - cy1))
    if mask.mean() > 0.4:
        return [], True  # camera moved or lighting changed: frame unusable for blobs
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out, edge = [], 0.02 * w
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (min_frac * content_area <= area <= max_frac * content_area):
            continue
        if max(bw / max(1, bh), bh / max(1, bw)) > 6:
            continue
        if x <= cx1 + edge or y <= cy1 + edge or x + bw >= cx2 - edge or y + bh >= cy2 - edge:
            continue
        box = [float(x), float(y), float(x + bw), float(y + bh)]
        if any(inside_fraction(box, a) > 0.7 for a in actor.boxes):
            continue  # part of the person / vehicle itself
        region = labels[y:y + bh, x:x + bw] == i
        out.append((box, float(change[y:y + bh, x:x + bw][region].mean())))
    return out, False


def link(per_frame: list[list[Observation]], max_gap: int = 12, min_iou: float = 0.25) -> list[Track]:
    """Greedy overlap linking; a track may be unseen for up to `max_gap` frames (occluded)."""
    tracks: list[Track] = []
    active: list[Track] = []
    for k, observations in enumerate(per_frame):
        active = [t for t in active if k - t.last.k <= max_gap]
        pairs = sorted(((iou(o.box, t.last.box), oi, ti) for oi, o in enumerate(observations)
                        for ti, t in enumerate(active)), reverse=True)
        used_o, used_t = set(), set()
        for score, oi, ti in pairs:
            if score < min_iou or oi in used_o or ti in used_t:
                continue
            active[ti].obs.append(observations[oi])
            used_o.add(oi)
            used_t.add(ti)
        for oi, o in enumerate(observations):
            if oi not in used_o:
                t = Track(len(tracks), [o])
                tracks.append(t)
                active.append(t)
    return tracks


def split_settled(tracks: list[Track], min_seconds: float = 1.0, still_iou: float = 0.8) -> list[Track]:
    """Add the settled end of a drifting track as a track of its own.

    When people are missed by the detector (dark scenes, blurred people), their bodies and the things they carry
    form one changing region that drifts until it settles where the things were left. That track "moves", so it
    never looks like an object left behind. Its last part, where the box stays the same for at least
    `min_seconds`, is added as a new track that begins when the region settled. The original track is kept.
    """
    out = list(tracks)
    for tr in tracks:
        if len(tr.obs) < 6:
            continue
        end = tr.last.box
        i = len(tr.obs) - 1
        while i > 0 and iou(tr.obs[i - 1].box, end) >= still_iou:
            i -= 1
        if i < 3 or tr.last.t - tr.obs[i].t < min_seconds:
            continue      # still from (almost) the start, or settled too briefly
        out.append(Track(len(out), list(tr.obs[i:])))
    return out


def merge_sources(blob_obs: list[Observation], item_obs: list[Observation]) -> list[Observation]:
    """A detector box overlapping a blob describes the same object: keep the blob box, attach the item."""
    out = list(blob_obs)
    for it in item_obs:
        match = max(out, key=lambda o: iou(o.box, it.box), default=None)
        # Same object only if the detector box covers most of the region: a small detection
        # inside a large region (e.g. a cigarette on a pile of bags) must not name the whole region.
        if match is not None and (iou(match.box, it.box) > 0.3 or inside_fraction(match.box, it.box) > 0.6):
            if match.item is None or it.item["confidence"] > match.item["confidence"]:
                match.item = it.item
        else:
            out.append(it)
    return out
