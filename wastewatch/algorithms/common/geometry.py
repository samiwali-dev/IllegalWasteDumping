"""Box helpers. Boxes are [x1, y1, x2, y2] in pixels."""
from __future__ import annotations

import numpy as np


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def inside_fraction(a, b) -> float:
    """Fraction of box a that lies inside box b."""
    return intersection(a, b) / max(1e-6, area(a))


def centre(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def centre_inside(inner, outer) -> bool:
    cx, cy = centre(inner)
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def gap(a, others) -> float:
    """Smallest edge-to-edge distance from box a to any box in others (0 when touching)."""
    if others is None or len(others) == 0:
        return float("inf")
    o = np.asarray(others, dtype=float).reshape(-1, 4)
    dx = np.maximum(0, np.maximum(o[:, 0] - a[2], a[0] - o[:, 2]))
    dy = np.maximum(0, np.maximum(o[:, 1] - a[3], a[1] - o[:, 3]))
    return float(np.min(np.hypot(dx, dy)))


def scale_box(b, s: float):
    return [round(float(v) * s, 1) for v in b]


def nms_keep(rows, key="confidence", threshold=0.5):
    """Keep the strongest row per overlapping group (rows have 'bbox_xyxy')."""
    kept = []
    for r in sorted(rows, key=lambda r: -r[key]):
        if all(iou(r["bbox_xyxy"], k["bbox_xyxy"]) < threshold and inside_fraction(r["bbox_xyxy"], k["bbox_xyxy"]) < 0.8
               for k in kept):
            kept.append(r)
    return kept
