"""User-made labels: when the object was released and where it lies (fit/validation videos only).

One JSON per video in datasets/labels_v4/:
  {"video_id": "vid0004.mp4", "release_time": 9.4, "box": [x1, y1, x2, y2] | null,
   "visible": true, "frame_size": [w, h], "labeller": "...", "saved_at": "ISO time",
   "action_start": 8.1 | null, "action_end": 10.2 | null, "kind": "littering" | "dumping" | null}
`box` is in source-video pixels; `visible: false` means the object cannot be seen.
`action_start` / `action_end` bound the whole act (from picking the item up to letting it go and stepping away),
so a model can learn when an action begins and ends, not only one moment. `kind` is the labeller's reading of
the act (a small item = littering; a bulky load, several items or from a vehicle = dumping). All three are
optional so older labels stay valid.

Several items in one video: "objects" is a list, one entry per item, each with its own release_time, box,
visible, action_start and action_end. The top-level fields copy the FIRST item so code that reads one item
keeps working. A label saved before the list existed has no "objects": `objects(record)` reads it as one item.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from wastewatch import config, external, protocol


def _path(video_id: str):
    return config.LABELS_V4 / f"{protocol.require(video_id).stem}.json"


def load(video_id: str) -> dict | None:
    path = _path(video_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


KINDS = ("littering", "dumping")


def _clean(duration: float, release_time: float, box: list[float] | None, visible: bool,
           frame_size: tuple[int, int], action_start: float | None, action_end: float | None) -> dict:
    """Checks shared by every label: times in range, start < release < end, a box for a visible object."""
    limit = max(duration, 1e6)
    if not 0 <= release_time <= limit:
        raise ValueError("release_time out of range")
    for name, value in (("action_start", action_start), ("action_end", action_end)):
        if value is not None and not 0 <= value <= limit:
            raise ValueError(f"{name} out of range")
    if action_start is not None and action_end is not None:
        if action_start >= action_end:
            raise ValueError("action_start must be before action_end")
        if not action_start <= release_time <= action_end:
            raise ValueError("The release moment must lie inside the action span")
    if visible:
        if box is None or len(box) != 4:
            raise ValueError("A visible object needs a box [x1, y1, x2, y2]")
        x1, y1, x2, y2 = (float(v) for v in box)
        w, h = frame_size
        x1, x2 = sorted((max(0.0, min(w, x1)), max(0.0, min(w, x2))))
        y1, y2 = sorted((max(0.0, min(h, y1)), max(0.0, min(h, y2))))
        if x2 - x1 < 3 or y2 - y1 < 3:
            raise ValueError("Box is too small")
        box = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
    else:
        box = None
    return dict(release_time=round(float(release_time), 2), box=box, visible=bool(visible),
                frame_size=list(frame_size),
                action_start=None if action_start is None else round(float(action_start), 2),
                action_end=None if action_end is None else round(float(action_end), 2))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


MAX_OBJECTS = 20
OBJECT_KEYS = ("release_time", "box", "visible", "action_start", "action_end")


def objects(record: dict | None) -> list[dict]:
    """The labelled items of a record: its "objects" list, or the single top-level item of an older label."""
    if not record:
        return []
    if "objects" in record:
        return list(record["objects"])
    if record.get("abandoned") is False or record.get("release_time") is None:
        return []
    return [{k: record.get(k) for k in OBJECT_KEYS}]


def _clean_objects(duration: float, items: list[dict], frame_size: tuple[int, int]) -> list[dict]:
    if len(items) > MAX_OBJECTS:
        raise ValueError(f"At most {MAX_OBJECTS} items per video")
    out = []
    for i, it in enumerate(items, 1):
        if it.get("release_time") is None:
            raise ValueError(f"Item {i}: release_time is needed")
        try:
            f = _clean(duration, float(it["release_time"]), it.get("box"), bool(it.get("visible", True)),
                       frame_size, it.get("action_start"), it.get("action_end"))
        except ValueError as exc:
            raise ValueError(f"Item {i}: {exc}") from exc
        out.append({k: f[k] for k in OBJECT_KEYS})
    return sorted(out, key=lambda o: o["release_time"])


def _with_first(items: list[dict], frame_size) -> dict:
    """Top-level copy of the first item (or empty fields when there is none)."""
    first = items[0] if items else dict(release_time=None, box=None, visible=False, action_start=None, action_end=None)
    return dict(**first, frame_size=list(frame_size), objects=items)


def _legacy(release_time, box, visible, action_start, action_end) -> list[dict]:
    return [dict(release_time=release_time, box=box, visible=visible, action_start=action_start, action_end=action_end)]


def save(video_id: str, release_time: float | None = None, box: list[float] | None = None, visible: bool = True,
         frame_size: tuple[int, int] = (0, 0), labeller: str = "", action_start: float | None = None,
         action_end: float | None = None, kind: str | None = None, items: list[dict] | None = None) -> dict:
    """`items` (several objects) or the single-object arguments."""
    video = protocol.require(video_id)
    if video.label != 1:
        raise protocol.ProtocolError("Only dumping videos are labelled")
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if items is None:
        items = _legacy(release_time, box, visible, action_start, action_end)
    if not items:
        raise ValueError("A dumping video needs at least one item")
    clean = _clean_objects(video.duration, items, frame_size)
    record = dict(video_id=video.video_id, split=video.split, **_with_first(clean, frame_size),
                  labeller=labeller[:60], kind=kind, saved_at=_now())
    config.LABELS_V4.mkdir(parents=True, exist_ok=True)
    _path(video_id).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def all_labels(split: str | None = None) -> dict[str, dict]:
    out = {}
    if not config.LABELS_V4.is_dir():
        return out
    for path in sorted(config.LABELS_V4.glob("vid*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if protocol.is_test(record["video_id"]):
            continue  # never trust a test label that somehow got here
        if split is None or record.get("split") == split:
            out[record["video_id"]] = record
    return out


# ------------------------------------------------------------------ outside test sets (e.g. ABODA)
# One JSON per video in datasets/labels_external/<dataset>/, kept apart from labels_v4 so it can never be
# trained on by mistake:
#   {"dataset": "aboda", "video_id": "video3.avi", "abandoned": true, "release_time": 58.2, "box": [...],
#    "visible": true, "frame_size": [w, h], "action_start": ..., "action_end": ..., "labeller": ..., "saved_at": ...}
# `abandoned: false` means no object is left behind in the video (release_time and box are then null).
# Several items left behind go in "objects" (see the module docstring); older labels hold one item.

def _ext_path(dataset: str, video_id: str):
    v = external.require(dataset, video_id)
    return config.LABELS_EXTERNAL / dataset / f"{v.stem}.json"


def load_external(dataset: str, video_id: str) -> dict | None:
    path = _ext_path(dataset, video_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def save_external(dataset: str, video_id: str, abandoned: bool, release_time: float | None = None,
                  box: list[float] | None = None, visible: bool = True, frame_size: tuple[int, int] = (0, 0),
                  labeller: str = "", action_start: float | None = None, action_end: float | None = None,
                  items: list[dict] | None = None) -> dict:
    v = external.require(dataset, video_id)
    if abandoned:
        if items is None:
            if release_time is None:
                raise ValueError("release_time is needed when an object is left behind")
            items = _legacy(release_time, box, visible, action_start, action_end)
        if not items:
            raise ValueError("Mark at least one item, or choose 'nothing left behind'")
        clean = _clean_objects(v.duration, items, frame_size)
    else:
        clean = []
    record = dict(dataset=dataset, video_id=v.video_id, abandoned=bool(abandoned), **_with_first(clean, frame_size),
                  labeller=labeller[:60], saved_at=_now())
    path = _ext_path(dataset, video_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def all_external(dataset: str) -> dict[str, dict]:
    folder = config.LABELS_EXTERNAL / dataset
    names = {v.stem: v.video_id for v in external.videos(dataset)}
    out = {}
    if folder.is_dir():
        for path in sorted(folder.glob("*.json")):
            if path.stem in names:
                out[names[path.stem]] = json.loads(path.read_text(encoding="utf-8"))
    return out

