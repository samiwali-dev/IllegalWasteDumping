"""Data protocol: which videos may be used for what.

* fit (320) / validation (80): stratified split of the official train videos,
  seed 42 (identical to the v1-v3 split so results stay comparable).
* test (100): official test videos. Development code only ever sees their IDs
  (to refuse them). Their labels are read only by `final_test_records()`, which
  the one-time report-only evaluation calls.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from wastewatch import config


class ProtocolError(ValueError):
    """Raised when code tries to use a video for something it is not allowed for."""


@dataclass(frozen=True)
class Video:
    video_id: str            # "vid0001.mp4"
    split: str               # "fit" | "validation"
    label: int               # 1 dumping, 0 normal
    event_time: float | None  # annotated event second (dumping only); scoring only, never an input
    duration: float
    fps: float

    @property
    def path(self) -> Path:
        return config.MIVIA / "train" / "videos" / self.video_id

    @property
    def stem(self) -> str:
        return Path(self.video_id).stem


def _read_label(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    label = str(data["label"]).lower() == "true"
    meta = data.get("metadata", {})
    stamp = data.get("timestamp")
    return dict(video_id=meta.get("video_id") or path.with_suffix(".mp4").name, label=int(label),
                event_time=float(stamp) if label and stamp is not None and float(stamp) >= 0 else None,
                duration=float(meta.get("duration", 0.0)), fps=float(meta.get("frame_rate", 0.0)))


@lru_cache(maxsize=1)
def _development() -> tuple[tuple[Video, ...], tuple[Video, ...]]:
    rows = [_read_label(p) for p in sorted((config.MIVIA / "train" / "labels").glob("vid*.json"))]
    if len({r["video_id"] for r in rows}) != len(rows):
        raise ProtocolError("Duplicate train video IDs")
    rng = random.Random(config.SEED)
    fit, validation = [], []
    for label in (0, 1):
        group = sorted((r for r in rows if r["label"] == label), key=lambda r: r["video_id"])
        rng.shuffle(group)
        n_val = round(len(group) * config.VALIDATION_FRACTION)
        validation += [Video(split="validation", **r) for r in group[:n_val]]
        fit += [Video(split="fit", **r) for r in group[n_val:]]
    fit.sort(key=lambda v: v.video_id)
    validation.sort(key=lambda v: v.video_id)
    if set(v.video_id for v in fit) & set(v.video_id for v in validation):
        raise ProtocolError("Fit/validation overlap")
    if set(v.video_id for v in fit + validation) & test_ids():
        raise ProtocolError("A test video is in the development split")
    return tuple(fit), tuple(validation)


def fit_videos() -> list[Video]:
    return list(_development()[0])


def validation_videos() -> list[Video]:
    return list(_development()[1])


def development_videos() -> list[Video]:
    return fit_videos() + validation_videos()


@lru_cache(maxsize=1)
def test_ids() -> frozenset[str]:
    """IDs only, so development code can refuse test videos without reading their labels."""
    return frozenset(p.with_suffix(".mp4").name for p in (config.MIVIA / "test" / "labels").glob("vid*.json"))


def is_test(video_id: str) -> bool:
    return Path(video_id).with_suffix(".mp4").name in test_ids()


def require(video_id: str, *allowed: str) -> Video:
    """Return the development video, or raise if it is a test video / not in an allowed split."""
    name = Path(video_id).with_suffix(".mp4").name
    if is_test(name):
        raise ProtocolError(f"{name} is an official test video and cannot be used for development")
    for v in development_videos():
        if v.video_id == name and (not allowed or v.split in allowed):
            return v
    raise ProtocolError(f"{name} is not in the {'/'.join(allowed) or 'development'} split")


def final_test_records(acknowledge: str) -> list[dict]:
    """Official test labels for the ONE report-only evaluation. Requires an explicit acknowledgement."""
    if acknowledge != "report-only, no changes afterwards":
        raise ProtocolError("final_test_records is only for the report-only final evaluation")
    rows = [_read_label(p) for p in sorted((config.MIVIA / "test" / "labels").glob("vid*.json"))]
    for r in rows:
        r["path"] = config.MIVIA / "test" / "videos" / r["video_id"]
    return rows
