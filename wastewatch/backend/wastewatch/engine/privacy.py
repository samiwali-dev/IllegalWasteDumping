"""Privacy masking for every stored image and clip.

Two independent layers, because surveillance faces are often too small or turned away for a
face detector alone:
1. head regions (always on): the top part of every detected person box is pixelated;
2. faces (when the model file is present): OpenCV's YuNet face detector
   (weights/face_detection_yunet_2023mar.onnx, from the OpenCV model zoo). OpenCV 5 removed the
   old Haar cascades, so without that file only layer 1 runs. `face_detector_available()` reports it.
No face recognition, embedding or identity matching is done anywhere.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

from wastewatch import config

YUNET_PATH = config.WEIGHTS / "face_detection_yunet_2023mar.onnx"
_LOCK = threading.Lock()
_YUNET = None


def face_detector_available() -> bool:
    return YUNET_PATH.is_file() and hasattr(cv2, "FaceDetectorYN")


def head_box(person, frame_w: int, frame_h: int):
    """Head region of a person box [x1, y1, x2, y2]: top ~22% of the height, at most 0.8x the width."""
    x1, y1, x2, y2 = (float(v) for v in person)
    w, h = x2 - x1, y2 - y1
    hh = min(0.22 * h, 0.8 * w) if h > 0 else 0
    hw = min(w, max(hh * 1.1, 0.6 * w))
    cx = (x1 + x2) / 2
    box = [cx - hw / 2, y1 - 0.05 * hh, cx + hw / 2, y1 + hh]
    return [int(max(0, box[0])), int(max(0, box[1])), int(min(frame_w, box[2])), int(min(frame_h, box[3]))]


def faces(frame: np.ndarray) -> list[list[int]]:
    """Face boxes from YuNet, or [] when the model file is not installed."""
    global _YUNET
    if not face_detector_available():
        return []
    h, w = frame.shape[:2]
    scale = min(1.0, 1280 / max(w, 1))
    img = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    with _LOCK:
        if _YUNET is None:
            _YUNET = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (img.shape[1], img.shape[0]), 0.6, 0.3, 5000)
        _YUNET.setInputSize((img.shape[1], img.shape[0]))
        _, found = _YUNET.detect(img)
    if found is None:
        return []
    return [[int(x / scale), int(y / scale), int((x + fw) / scale), int((y + fh) / scale)] for x, y, fw, fh in found[:, :4]]


def pixelate(frame: np.ndarray, box, blocks: int = 8) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    region = frame[y1:y2, x1:x2]
    cell = max(3, min(x2 - x1, y2 - y1) // blocks)          # each mosaic cell is `cell` pixels wide
    small = cv2.resize(region, (max(1, (x2 - x1) // cell), max(1, (y2 - y1) // cell)), interpolation=cv2.INTER_AREA)
    frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def mask(frame: np.ndarray, person_boxes=(), detect_faces: bool = True) -> tuple[np.ndarray, int]:
    """Return (masked copy, number of masked regions)."""
    out = frame.copy()
    h, w = out.shape[:2]
    regions = [head_box(b, w, h) for b in person_boxes]
    if detect_faces:
        regions += faces(out)
    for r in regions:
        pad = int(0.15 * max(r[2] - r[0], r[3] - r[1]))
        pixelate(out, [r[0] - pad, r[1] - pad, r[2] + pad, r[3] + pad])
    return out, len(regions)
