"""Streaming, bounded-memory pass over the whole video timeline.

One sequential decode of every frame produces, at the same time:
* the 24-frame whole-video clip (112 px) for the SVM, MLP and clip-MoViNet, and
* overlapping 3-second windows (24 frames at 8 fps, 172 px) for the window-MoViNet.

Coverage per mode (the window model was trained on 8 fps windows, so its input rate stays 8 fps):
  fast      one 8 fps phase, a window every 8 sampled frames (1.0 s hop)
  balanced  one 8 fps phase, a window every 4 sampled frames (0.5 s hop; the training protocol)
  high      ceil(source_fps / 8) phases (max 4) offset in time, a window every 2 frames (0.25 s hop).
            Every decoded source frame (up to 32 fps) enters at least one window, so a short action
            between the frames of one 8 fps phase is still seen.
Memory is bounded: per phase only the last 24 letterboxed frames are kept, and windows are scored
in batches. Timestamps come from the container (CAP_PROP_POS_MSEC), so variable-frame-rate videos
keep their real times; if the container gives none, index / fps is used.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from algorithms.common import clips as C

MODES = {
    "fast": dict(stride=8, phases=1),
    "balanced": dict(stride=4, phases=1),
    "high": dict(stride=2, phases=None),   # phases from the source frame rate
}


class Cancelled(Exception):
    pass


@dataclass
class TimelineResult:
    duration: float
    fps: float
    frame_count: int
    width: int
    height: int
    clip: np.ndarray | None                    # [24,112,112,3] RGB or None if too short
    centres: np.ndarray                        # window centre times (s), sorted
    scores: np.ndarray                         # window-model probabilities
    phases: int
    stride: int
    frames_decoded: int
    frames_in_windows: int
    windows: int
    timings: dict = field(default_factory=dict)


def _phases(mode: str, fps: float) -> int:
    p = MODES[mode]["phases"]
    return p if p else int(min(4, max(1, math.ceil(fps / C.WINDOW_FPS - 1e-6))))


def scan(path, mode: str = "balanced", progress=None, cancelled=None, batch: int = 16, model=None,
         device=None) -> TimelineResult:
    """Decode the whole video once. `progress(fraction, stage)`; `cancelled()` -> True aborts."""
    import time
    import torch
    from wastewatch import config
    from algorithms.movinet import movinet as M

    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode}")
    device = device or config.device()
    model = model or M.load(M.WINDOW_PATH, device)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Cannot open the video (unsupported format or corrupted file)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not fps or fps > 240 or fps != fps:
        fps = 30.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    phases = _phases(mode, fps)
    stride = MODES[mode]["stride"]
    hop = 1.0 / C.WINDOW_FPS
    offsets = [k * hop / phases for k in range(phases)]
    buffers = [deque(maxlen=C.WINDOW_FRAMES) for _ in range(phases)]
    buf_times = [deque(maxlen=C.WINDOW_FRAMES) for _ in range(phases)]
    next_t = list(offsets)
    since = [0] * phases
    emitted_last = [False] * phases
    clip_wanted = set(C.sample_indices(count)) if count >= C.CLIP_FRAMES else set()
    clip_frames: dict[int, np.ndarray] = {}
    pending, pending_c = [], []
    centres, scores = [], []
    used_frames = 0
    timings = dict(decode=0.0, model=0.0)

    def flush():
        if not pending:
            return
        t0 = time.perf_counter()
        with torch.inference_mode():
            x = M.to_tensor(np.stack(pending), device)
            scores.extend(torch.sigmoid(model(x)).reshape(-1).float().cpu().tolist())
        centres.extend(pending_c)
        pending.clear(); pending_c.clear()
        timings["model"] += time.perf_counter() - t0

    def emit(k):
        pending.append(np.stack(buffers[k]))
        pending_c.append(float(buf_times[k][C.WINDOW_FRAMES // 2]))
        if len(pending) >= batch:
            flush()

    index, last_ms, t_prev = -1, None, -1.0
    t_decode = time.perf_counter()
    try:
        while cap.grab():
            index += 1
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = ms / 1000.0 if (ms and ms != last_ms) else index / fps
            if t <= t_prev:              # some containers repeat or reorder stamps: keep time monotonic
                t = t_prev + 1e-3
            t_prev, last_ms = t, ms
            due = [k for k in range(phases) if t + 1e-6 >= next_t[k]]
            need_clip = index in clip_wanted
            if due or need_clip:
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                if need_clip:
                    clip_frames[index] = C.letterbox_rgb(frame, C.CLIP_SIZE)
                if due:
                    small = C.letterbox_rgb(frame, C.WINDOW_SIZE)
                    used_frames += 1
                    for k in due:
                        while next_t[k] <= t + 1e-6:
                            next_t[k] += hop
                        buffers[k].append(small)
                        buf_times[k].append(t)
                        since[k] += 1
                        emitted_last[k] = False
                        if len(buffers[k]) == C.WINDOW_FRAMES and (since[k] >= stride or len(centres) + len(pending) == 0):
                            since[k] = 0
                            emitted_last[k] = True
                            emit(k)
            if index % 50 == 0:
                if cancelled and cancelled():
                    raise Cancelled()
                if progress and count:
                    progress(min(0.99, index / count), "timeline")
        # end of video: make sure the final frames are covered, and pad very short videos
        for k in range(phases):
            if buffers[k] and not emitted_last[k]:
                while len(buffers[k]) < C.WINDOW_FRAMES:
                    buffers[k].append(buffers[k][-1]); buf_times[k].append(buf_times[k][-1])
                emit(k)
        flush()
    finally:
        cap.release()
    timings["decode"] = time.perf_counter() - t_decode - timings["model"]
    if index < 0:
        raise ValueError("The video has no readable frames")
    duration = max(t_prev, (index + 1) / fps)
    clip = None
    if len(clip_frames) == C.CLIP_FRAMES:
        clip = np.stack([clip_frames[i] for i in sorted(clip_frames)])
    else:  # frame count in the header was wrong or the video is short: use the robust loader
        try:
            clip = C.load_clip(path)
        except ValueError:
            clip = None
    order = np.argsort(centres)
    return TimelineResult(duration=round(duration, 3), fps=fps, frame_count=index + 1, width=width, height=height,
                          clip=clip, centres=np.asarray(centres)[order], scores=np.asarray(scores)[order],
                          phases=phases, stride=stride, frames_decoded=index + 1, frames_in_windows=used_frames,
                          windows=len(centres), timings={k: round(v, 3) for k, v in timings.items()})
