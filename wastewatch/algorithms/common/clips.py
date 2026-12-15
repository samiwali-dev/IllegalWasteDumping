"""Model inputs from a video.

* clip:    24 frames spread evenly over the whole video, 112x112 letterboxed RGB
           (the input of SVM, MLP and clip-MoViNet; identical to v1-v3 sampling).
* windows: every frame at 8 fps, 172x172 letterboxed RGB; 24-frame windows (3 s)
           for the window MoViNet.
Training caches (development videos only) live in datasets/v4_cache and datasets/window_cache.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from wastewatch import config, protocol

CLIP_FRAMES = 24
CLIP_SIZE = 112
WINDOW_FPS = 8.0
WINDOW_FRAMES = 24
WINDOW_SIZE = 172
CLIP_CACHE = config.DATASETS / "v4_cache" / "clip112"
WINDOW_CACHE = config.DATASETS / "window_cache"   # same format as v3 (reused)


def letterbox_rgb(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    s = min(size / w, size / h)
    sw, sh = max(1, min(size, round(w * s))), max(1, min(size, round(h * s)))
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), np.uint8)
    y, x = (size - sh) // 2, (size - sw) // 2
    canvas[y:y + sh, x:x + sw] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return canvas


def sample_indices(frame_count: int, n: int = CLIP_FRAMES) -> list[int]:
    if frame_count < n:
        raise ValueError(f"Video has {frame_count} frames; {n} are needed")
    last = frame_count - 1
    return [round(i * last / (n - 1)) for i in range(n)]


def load_clip(path: str | Path, n: int = CLIP_FRAMES, size: int = CLIP_SIZE) -> np.ndarray:
    """[n, size, size, 3] uint8 RGB, frames evenly spread over the whole video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        wanted = set(sample_indices(count, n)) if count >= n else None
        frames, index = [], -1
        while cap.grab():
            index += 1
            if wanted is not None and index not in wanted:
                continue
            ok, frame = cap.retrieve()
            if ok:
                frames.append(letterbox_rgb(frame, size))
    finally:
        cap.release()
    if wanted is None or len(frames) != n:
        # Header frame count can be wrong: fall back to decoding everything.
        frames_all = []
        cap = cv2.VideoCapture(str(path))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_all.append(frame)
        cap.release()
        if len(frames_all) < n:
            raise ValueError(f"Video has only {len(frames_all)} readable frames")
        frames = [letterbox_rgb(frames_all[i], size) for i in sample_indices(len(frames_all), n)]
    return np.stack(frames)


def cached_clip(video: protocol.Video) -> np.ndarray:
    CLIP_CACHE.mkdir(parents=True, exist_ok=True)
    path = CLIP_CACHE / f"{video.stem}.npy"
    if not path.is_file():
        np.save(path, load_clip(video.path))
    return np.load(path)


def decode_windows(path: str | Path, fps: float = WINDOW_FPS, size: int = WINDOW_SIZE):
    """(frames uint8 [N,size,size,3] RGB, times float32 [N]) at ~fps."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, times, index, next_t = [], [], -1, 0.0
    try:
        while cap.grab():
            index += 1
            t = index / src_fps
            if t + 1e-6 < next_t:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            frames.append(letterbox_rgb(frame, size))
            times.append(t)
            next_t += 1.0 / fps
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Could not decode video: {path}")
    return np.stack(frames), np.asarray(times, dtype=np.float32)


def cached_windows(video: protocol.Video):
    WINDOW_CACHE.mkdir(parents=True, exist_ok=True)
    f, t = WINDOW_CACHE / f"{video.stem}_frames.npy", WINDOW_CACHE / f"{video.stem}_times.npy"
    if not (f.is_file() and t.is_file()):
        frames, times = decode_windows(video.path)
        np.save(f, frames)
        np.save(t, times)
    return np.load(f, mmap_mode="r"), np.load(t)


def window_starts(n_frames: int, stride: int = 4) -> list[int]:
    last = max(0, n_frames - WINDOW_FRAMES)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def window_clip(frames, start: int) -> np.ndarray:
    idx = np.clip(np.arange(start, start + WINDOW_FRAMES), 0, len(frames) - 1)
    return np.asarray(frames[idx])
