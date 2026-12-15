"""Name waste items and give their bin.

Hybrid detector:
* trained: YOLOv8s trained on TACO with catalogue item ids as classes (artifacts/waste_yolo.pt)
* open vocabulary: YOLO-World prompted for catalogue items TACO does not cover
  (pen, dates, water jerrycan, umbrella, cloth/ihram, razor, syringe, mask, fruit peel)
Without the trained model, YOLO-World covers the whole catalogue.

Entry points:
  detect(image)               whole image (+ tiles for large/wide images)
  name_region(frame, box)     name one located object from a padded crop
"""
from __future__ import annotations

from pathlib import Path

import threading

import cv2
import numpy as np

from wastewatch import config
from algorithms.common.geometry import centre_inside, iou, nms_keep
from wastewatch.waste.catalog import BY_ID, CATALOG, describe

TRAINED_PATH = Path(__file__).resolve().parent / "waste_yolo.pt"
WORLD_PATH = Path(__file__).resolve().parent / "yolov8s-worldv2.pt"
CLIP_TEXT_DIR = Path(__file__).resolve().parent / "clip"   # CLIP ViT-B/32 text encoder used by YOLO-World (clip/ViT-B-32.pt)
CONFIDENCE = 0.25
WORLD_CONFIDENCE = 0.15

_LOCK = threading.Lock()
_TRAINED = None
_WORLD = None
_WORLD_OWNERS: list[str] = []


def _trained():
    global _TRAINED
    if _TRAINED is None and TRAINED_PATH.is_file():
        from ultralytics import YOLO
        model = YOLO(str(TRAINED_PATH))
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        unknown = [n for n in names.values() if n not in BY_ID]
        if unknown:
            raise ValueError(f"Waste model classes outside the catalogue: {unknown}")
        _TRAINED = (model, [names[i] for i in range(len(names))])
    return _TRAINED


def _world():
    """YOLO-World prompted only for catalogue items the trained model does not know."""
    global _WORLD, _WORLD_OWNERS
    if _WORLD is None:
        from ultralytics import YOLO
        covered = set(_trained()[1]) if _trained() else set()
        prompts, owners = [], []
        for item in CATALOG:
            if item["id"] in covered:
                continue
            prompts += item["prompts"]
            owners += [item["id"]] * len(item["prompts"])
        if not prompts:
            _WORLD = False
            return None
        from ultralytics.nn import text_model
        text_model.WEIGHTS_DIR = CLIP_TEXT_DIR.parent   # Ultralytics loads CLIP from <WEIGHTS_DIR>/clip: this folder
        model = YOLO(str(WORLD_PATH))
        model.set_classes(prompts)
        _WORLD, _WORLD_OWNERS = model, owners
    return _WORLD or None


def backend() -> str:
    parts = []
    if _trained():
        parts.append("taco_yolov8s")
    if _world():
        parts.append("yolo_world")
    return "+".join(parts)


def _rows(result, owners, offset=(0, 0), source=""):
    out = []
    if result.boxes is None:
        return out
    for box, score, cls in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(),
                               result.boxes.cls.cpu().tolist()):
        x1, y1, x2, y2 = box
        out.append(dict(describe(owners[int(cls)]), confidence=round(float(score), 4), source=source,
                        bbox_xyxy=[round(x1 + offset[0], 1), round(y1 + offset[1], 1),
                                   round(x2 + offset[0], 1), round(y2 + offset[1], 1)]))
    return out


def _predict(images, offsets, conf_trained, conf_world, imgsz, per_image=False):
    per = [[] for _ in images]
    with _LOCK:
        trained = _trained()
        if trained:
            for i, (r, off) in enumerate(zip(trained[0].predict(images, conf=conf_trained, imgsz=imgsz,
                                                                device=config.device(), verbose=False), offsets)):
                per[i] += _rows(r, trained[1], off, "taco_yolov8s")
        world = _world()
        if world:
            for i, (r, off) in enumerate(zip(world.predict(images, conf=conf_world, imgsz=imgsz,
                                                           device=config.device(), verbose=False), offsets)):
                per[i] += _rows(r, _WORLD_OWNERS, off, "yolo_world")
    return per if per_image else [row for rows in per for row in rows]


def detect(image: np.ndarray, confidence: float = CONFIDENCE, tiles: bool | None = None) -> list[dict]:
    """Waste items in a BGR image. Wide images (> 1000 px) are also scanned in 3x2 tiles."""
    if image is None or image.ndim != 3:
        raise ValueError("Expected a BGR colour image")
    h, w = image.shape[:2]
    images, offsets = [image], [(0, 0)]
    if tiles or (tiles is None and w > 1000):
        cols, rows_n, overlap = 3, 2, 0.25
        tw, th = int(w / cols * (1 + overlap)), int(h / rows_n * (1 + overlap))
        for r in range(rows_n):
            for c in range(cols):
                x = int(min(w - tw, max(0, c * w / cols - overlap * w / cols / 2)))
                y = int(min(h - th, max(0, r * h / rows_n - overlap * h / rows_n / 2)))
                images.append(image[y:y + th, x:x + tw])
                offsets.append((x, y))
    rows = _predict(images, offsets, confidence, max(WORLD_CONFIDENCE, confidence * 0.6), 640)
    # A box from a tile that covers most of the frame is usually background.
    rows = [r for r in rows if (r["bbox_xyxy"][2] - r["bbox_xyxy"][0]) * (r["bbox_xyxy"][3] - r["bbox_xyxy"][1]) < 0.6 * w * h]
    return nms_keep(rows)


def detect_batch(frames: list[np.ndarray], confidence: float = CONFIDENCE, batch: int = 16) -> list[list[dict]]:
    """Whole-frame detection for many frames at once (video use)."""
    out = []
    for i in range(0, len(frames), batch):
        chunk = frames[i:i + batch]
        rows = _predict(chunk, [(0, 0)] * len(chunk), confidence, max(WORLD_CONFIDENCE, confidence * 0.6), 640,
                        per_image=True)
        out += [nms_keep(r) for r in rows]
    return out


def name_region(frame: np.ndarray, box, confidence: float = 0.1) -> dict | None:
    """Best catalogue name for the object in `box` (source pixels), from a padded crop."""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    pad = max(120, round(max(x2 - x1, y2 - y1) * 2.5))
    cx1, cy1, cx2, cy2 = max(0, int(x1) - pad), max(0, int(y1) - pad), min(w, int(x2) + pad), min(h, int(y2) + pad)
    if cx2 - cx1 < 16 or cy2 - cy1 < 16:
        return None
    rows = _predict([frame[cy1:cy2, cx1:cx2]], [(cx1, cy1)], confidence, confidence, 640)
    target = [x1, y1, x2, y2]
    rows = [r for r in rows if iou(r["bbox_xyxy"], target) > 0.15 or centre_inside(target, r["bbox_xyxy"])
            or centre_inside(r["bbox_xyxy"], target)]
    return max(rows, key=lambda r: r["confidence"]) if rows else None


def summarize(detections: list[dict]) -> dict:
    from collections import Counter
    from wastewatch.waste.catalog import BINS
    by_bin = Counter(d["bin"] for d in detections)
    return dict(total=len(detections),
                bins={k: dict(count=by_bin.get(k, 0), **v) for k, v in BINS.items()})


def draw(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Boxes coloured by bin, English labels (OpenCV cannot render Arabic; the website shows Arabic)."""
    canvas = image.copy()
    s = max(0.5, canvas.shape[1] / 1600)
    for d in detections:
        c = d["bin_color"].lstrip("#")
        bgr = (int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16))
        x1, y1, x2, y2 = (int(round(v)) for v in d["bbox_xyxy"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, max(2, int(2 * s)))
        label = f"{d['name_en']} {d['confidence']:.0%} | {d['bin_en']}" if d.get("confidence") is not None else d["name_en"]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, 1)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), bgr, -1)
        cv2.putText(canvas, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas
