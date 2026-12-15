"""Download TACO (official annotations + Flickr 640 px images) and build a multi-class YOLO dataset.

Classes are catalogue item ids (see wastewatch/waste/taco_map.py). Train/val split is
by image with near-duplicate grouping (perceptual hash), seed 42, 85/15.
Output: datasets/taco/{images,labels}/{train,val}, datasets/taco/data.yaml, datasets/taco/report.json
Usage: python wastewatch/training/prepare_taco.py
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config
from wastewatch.waste.taco_map import TACO_TO_ITEM, detector_classes

ANNOTATIONS_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
MAX_BYTES = 20_000_000


def fetch(url: str, timeout: int = 30) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-prep/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("file too large")
    return data


def phash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    low = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].flatten()
    median = np.median(low[1:])
    return int("".join("1" if x > median else "0" for x in low), 2)


def download(image: dict, folder: Path) -> dict:
    out = folder / f"taco_{image['id']:04d}.jpg"
    url = image.get("flickr_640_url") or image.get("flickr_url")
    try:
        if not out.is_file():
            data = fetch(url)
            if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
                raise ValueError("not an image")
            out.write_bytes(data)
        data = out.read_bytes()
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        h, w = decoded.shape[:2]
        if abs((w / h) / (image["width"] / image["height"]) - 1) > 0.015:
            raise ValueError("aspect ratio differs from the annotated original")
        return dict(id=image["id"], file=out, width=w, height=h, phash=phash(decoded),
                    sha256=hashlib.sha256(data).hexdigest())
    except Exception as exc:  # recorded in the report, never silently dropped
        return dict(id=image["id"], error=f"{type(exc).__name__}: {exc}", url=url)


def split_groups(records: list[dict], seed: int = config.SEED, val_fraction: float = 0.15):
    """Near-duplicates (hash distance <= 6) stay in the same split."""
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if bin(records[i]["phash"] ^ records[j]["phash"]).count("1") <= 6:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[find(i)].append(r)
    keys = sorted(groups, key=lambda k: min(r["id"] for r in groups[k]))
    random.Random(seed).shuffle(keys)
    val, n_val = set(), round(len(records) * val_fraction)
    for k in keys:
        if len(val) >= n_val:
            break
        val.update(r["id"] for r in groups[k])
    return val


def main():
    root = config.TACO
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    ann_path = root / "annotations.json"
    if not ann_path.is_file():
        ann_path.write_bytes(fetch(ANNOTATIONS_URL, timeout=120))
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    missing = set(categories.values()) - set(TACO_TO_ITEM)
    if missing:
        raise SystemExit(f"Unmapped TACO categories: {sorted(missing)}")
    classes = detector_classes()
    index = {name: i for i, name in enumerate(classes)}

    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(download, img, raw) for img in coco["images"]]
        results = []
        for n, f in enumerate(as_completed(futures), 1):
            results.append(f.result())
            if n % 100 == 0:
                print(f"{n}/{len(futures)} images", flush=True)
    ok = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]
    by_id = {img["id"]: img for img in coco["images"]}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    ok = [r for r in ok if anns[r["id"]]]
    val_ids = split_groups(ok)

    counts = {"train": Counter(), "val": Counter()}
    for r in ok:
        split = "val" if r["id"] in val_ids else "train"
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        image = by_id[r["id"]]
        sx, sy = r["width"] / image["width"], r["height"] / image["height"]
        rows = []
        for a in anns[r["id"]]:
            x, y, w, h = a["bbox"]
            x1, y1 = max(0, x * sx), max(0, y * sy)
            x2, y2 = min(r["width"], (x + w) * sx), min(r["height"], (y + h) * sy)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            item = TACO_TO_ITEM[categories[a["category_id"]]]
            counts[split][item] += 1
            rows.append(f"{index[item]} {(x1 + x2) / 2 / r['width']:.6f} {(y1 + y2) / 2 / r['height']:.6f} "
                        f"{(x2 - x1) / r['width']:.6f} {(y2 - y1) / r['height']:.6f}")
        target = root / "images" / split / r["file"].name
        if not target.is_file():
            target.write_bytes(r["file"].read_bytes())
        (root / "labels" / split / r["file"].with_suffix(".txt").name).write_text("\n".join(rows) + "\n")

    yaml = [f"path: {root.as_posix()}", "train: images/train", "val: images/val", "names:"]
    yaml += [f"  {i}: {name}" for i, name in enumerate(classes)]
    (root / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    report = dict(source=ANNOTATIONS_URL, images_total=len(coco["images"]), images_used=len(ok),
                  images_failed=len(failed), train_images=len(ok) - len(val_ids & {r["id"] for r in ok}),
                  val_images=len(val_ids & {r["id"] for r in ok}), classes=classes,
                  boxes={k: dict(v) for k, v in counts.items()}, failures=failed[:50])
    (root / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    print({k: v for k, v in report.items() if k not in ("boxes", "failures")})


if __name__ == "__main__":
    main()
