"""Train the multi-class waste detector on TACO (catalogue item ids as classes).

Starts from COCO-pretrained YOLOv8s (official Ultralytics weights). Model selection uses the
TACO val split only. Output: wastewatch/artifacts/waste_yolo.pt + reports/waste_yolo.json
Usage: python wastewatch/training/train_waste_yolo.py [--epochs 120] [--imgsz 640]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config
from algorithms.waste_detector import waste


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--base", default="yolov8s.pt")
    args = parser.parse_args()

    from ultralytics import YOLO
    data = config.TACO / "data.yaml"
    runs = config.V4_ROOT / "runs"
    started = time.time()
    model = YOLO(args.base)
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=config.device(),
                project=str(runs), name="waste_yolo", exist_ok=True, seed=config.SEED, patience=30,
                cos_lr=True, close_mosaic=15, workers=4, plots=True, verbose=False)
    best = runs / "waste_yolo" / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=str(data), split="val", imgsz=args.imgsz, device=config.device(),
                                  verbose=False, plots=False)
    names = metrics.names
    per_class = {names[i]: round(float(v), 4) for i, v in zip(metrics.box.ap_class_index, metrics.box.maps[metrics.box.ap_class_index])}
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, waste.TRAINED_PATH)
    report = dict(data="TACO (pedropro/TACO), catalogue classes", split="TACO val (224 images)",
                  base=args.base, epochs=args.epochs, imgsz=args.imgsz,
                  precision=round(float(metrics.box.mp), 4), recall=round(float(metrics.box.mr), 4),
                  map50=round(float(metrics.box.map50), 4), map50_95=round(float(metrics.box.map), 4),
                  map50_95_per_class=per_class, train_minutes=round((time.time() - started) / 60, 1))
    (config.REPORTS / "waste_yolo.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
