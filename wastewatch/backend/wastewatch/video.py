"""One video decoder for the whole project."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def info(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        return VideoInfo(fps=cap.get(cv2.CAP_PROP_FPS) or 30.0, frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                         width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def sample(path: str | Path, fps: float, width: int | None = None, square: int | None = None,
           start: float | None = None, end: float | None = None):
    """Decode at about `fps` frames per second, optionally only [start, end] seconds (bounded memory:
    frames outside the range are never kept; the decoder seeks to `start`).

    `width` resizes keeping aspect ratio; `square` resizes to square x square (models).
    Returns (frames: list[np.ndarray BGR uint8], times: np.ndarray seconds, scale: float).
    `scale` maps source pixels to returned pixels (1.0 for square or no resize).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = source_fps / fps
    frames, times, next_index, index, scale = [], [], 0.0, -1, 1.0
    if start and start > 0:
        first = int(start * source_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        index = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        next_index = float(index + 1)
    try:
        while cap.grab():
            index += 1
            if end is not None and index / source_fps > end:
                break
            if index + 1e-6 < next_index:
                continue
            next_index += step
            ok, frame = cap.retrieve()
            if not ok:
                break
            if square:
                frame = cv2.resize(frame, (square, square), interpolation=cv2.INTER_AREA)
            elif width and frame.shape[1] != width:
                scale = width / frame.shape[1]
                frame = cv2.resize(frame, (width, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            frames.append(frame)
            times.append(index / source_fps)
    finally:
        cap.release()
    return frames, np.asarray(times, dtype=np.float64), scale


def frames_at(path: str | Path, seconds) -> list[np.ndarray | None]:
    """Full-resolution frames at the given times (None where unreadable)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    try:
        for s in seconds:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.clip(round(float(s) * fps), 0, max(0, count - 1))))
            ok, frame = cap.read()
            out.append(frame if ok else None)
    finally:
        cap.release()
    return out


def content_box(*images: np.ndarray, dark: float = 14.0) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) of the real picture, excluding black letterbox/pillarbox bars."""
    gray = np.maximum.reduce([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in images]).astype(np.float32)
    h, w = gray.shape
    rows = np.where(gray.mean(axis=1) > dark)[0]
    cols = np.where(gray.mean(axis=0) > dark)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, 0, w, h
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
