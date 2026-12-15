"""Hand-crafted video features (identical definitions to v1-v3).

flow_features:   320 = 4 time bins x 4x4 grid x (mean dx, mean dy, mean |v|, std |v|, moving ratio)
motion_features: 528 = 320 flow + 208 scene-change / frame-difference statistics (MLP input)
Input: clip [24, 112, 112, 3] uint8 RGB.
"""
from __future__ import annotations

import cv2
import numpy as np

SIZE = 112
GRID = 4
TIME_BINS = 4
FLOW_LIMIT = 20.0
MOTION_THRESHOLD = 1.5
FLOW_DIM = TIME_BINS * GRID * GRID * 5
MOTION_DIM = 528


def flow_features(clip: np.ndarray) -> np.ndarray:
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in clip]
    edges = np.linspace(0, SIZE, GRID + 1, dtype=int)
    pairs = []
    for a, b in zip(gray, gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, pyr_scale=0.5, levels=2, winsize=15,
                                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
        flow = np.clip(flow, -FLOW_LIMIT, FLOW_LIMIT)
        mag = cv2.magnitude(flow[..., 0], flow[..., 1])
        row = []
        for r in range(GRID):
            for c in range(GRID):
                cf = flow[edges[r]:edges[r + 1], edges[c]:edges[c + 1]]
                cm = mag[edges[r]:edges[r + 1], edges[c]:edges[c + 1]]
                row += [float(cf[..., 0].mean()), float(cf[..., 1].mean()), float(cm.mean()), float(cm.std()),
                        float(np.count_nonzero(cm > MOTION_THRESHOLD) / cm.size)]
        pairs.append(row)
    pairs = np.asarray(pairs, dtype=np.float32)
    return np.concatenate([b.mean(axis=0) for b in np.array_split(pairs, TIME_BINS, axis=0)]).astype(np.float32)


def motion_features(clip: np.ndarray) -> np.ndarray:
    base = flow_features(clip)
    rgb = clip.astype(np.float32) / 255.0
    gray = np.array([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in clip], dtype=np.float32) / 255.0
    edges = np.linspace(0, SIZE, GRID + 1, dtype=int)
    early, mid, late = rgb[:4].mean(axis=0), rgb[9:15].mean(axis=0), rgb[-4:].mean(axis=0)
    d_le = np.abs(late - early).mean(axis=-1)
    d_me = np.abs(mid - early).mean(axis=-1)
    d_lm = np.abs(late - mid).mean(axis=-1)
    bins = np.array_split(np.abs(gray[1:] - gray[:-1]), 4, axis=0)
    extra = []
    for r in range(GRID):
        y0, y1 = edges[r], edges[r + 1]
        for c in range(GRID):
            x0, x1 = edges[c], edges[c + 1]
            le = d_le[y0:y1, x0:x1]
            extra += [float(le.mean()), float(le.std()), float((le > 0.08).mean()),
                      float(d_me[y0:y1, x0:x1].mean()), float(d_lm[y0:y1, x0:x1].mean())]
            for b in bins:
                cb = b[:, y0:y1, x0:x1]
                extra += [float(cb.mean()), float(cb.std())]
    return np.concatenate([base, np.asarray(extra, dtype=np.float32)]).astype(np.float32)
