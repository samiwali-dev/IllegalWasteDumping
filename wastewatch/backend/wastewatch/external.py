"""Outside datasets used ONLY to test the drop rule and the locator, never to train or tune them.

ABODA (Abandoned Objects Dataset, https://github.com/kevinlin311tw/ABODA): 11 surveillance videos in which a
person leaves a bag or other item behind (indoor, outdoor, night, lighting changes, a crowd). It ships with
no labels, so the abandonment moment and the object's box are labelled by us (labels.save_external).
The MIVIA official test set was already used in v1-v3; this set has never been used to choose anything.

The original files are never changed. Browsers cannot play AVI, so a WebM copy with the same frame rate,
size and frame count (so times match) is made once in config.EXTERNAL_WEB for the labelling page.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2

from wastewatch import config

SETS = {
    "aboda": dict(folder="aboda", pattern="video*.avi",
                  title="ABODA: abandoned objects (test only)",
                  source="https://github.com/kevinlin311tw/ABODA"),
}


class UnknownVideo(ValueError):
    pass


@dataclass(frozen=True)
class ExtVideo:
    dataset: str
    video_id: str          # file name, e.g. "video3.avi"
    path: Path
    fps: float
    frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return round(self.frames / self.fps, 2) if self.fps else 0.0

    @property
    def stem(self) -> str:
        return self.path.stem


def _natural(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


@lru_cache(maxsize=8)
def _videos(dataset: str) -> tuple[ExtVideo, ...]:
    spec = SETS.get(dataset)
    if spec is None:
        raise UnknownVideo(f"Unknown dataset {dataset!r}")
    folder = config.EXTERNAL / spec["folder"]
    out = []
    for path in sorted(folder.glob(spec["pattern"]), key=lambda p: _natural(p.name)):
        cap = cv2.VideoCapture(str(path))
        fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if fps > 0 and frames > 0:
            out.append(ExtVideo(dataset, path.name, path, float(fps), frames, w, h))
    return tuple(out)


def videos(dataset: str) -> list[ExtVideo]:
    return list(_videos(dataset))


def require(dataset: str, video_id: str) -> ExtVideo:
    """Only names that are in the listing are accepted (no paths from the client reach the disk)."""
    for v in _videos(dataset):
        if v.video_id == video_id:
            return v
    raise UnknownVideo(f"{video_id!r} is not in {dataset}")


def web_path(v: ExtVideo) -> Path:
    return config.EXTERNAL_WEB / v.dataset / f"{v.stem}.webm"


def make_web_copy(v: ExtVideo, force: bool = False) -> Path:
    """Re-encode to VP8 WebM at the same fps and size; every frame is kept so frame k is at k / fps in both."""
    out = web_path(v)
    if out.is_file() and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.webm")
    cap = cv2.VideoCapture(str(v.path))
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"VP80"), v.fps, (v.width, v.height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("OpenCV cannot write VP8 WebM here")
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != v.width or frame.shape[0] != v.height:
            frame = cv2.resize(frame, (v.width, v.height))
        writer.write(frame)
        n += 1
    cap.release()
    writer.release()
    if n == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"No frames read from {v.path.name}")
    tmp.replace(out)
    return out
