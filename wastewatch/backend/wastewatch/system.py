"""System diagnostics: hardware, models present, storage, queue (read-only)."""
from __future__ import annotations

import os
import platform
import shutil

from wastewatch import __version__, config


def _gpu():
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        name = pynvml.nvmlDeviceGetName(h)
        return dict(name=name.decode() if isinstance(name, bytes) else name, memory_used_mb=round(mem.used / 2**20),
                    memory_total_mb=round(mem.total / 2**20), utilization_pct=util.gpu)
    except Exception:
        return None


def resources() -> dict:
    import psutil
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    return dict(cpu_pct=psutil.cpu_percent(interval=None), cpu_count=psutil.cpu_count(), ram_used_pct=vm.percent,
                ram_total_mb=round(vm.total / 2**20), process_rss_mb=round(proc.memory_info().rss / 2**20), gpu=_gpu())


def _size(path):
    total = 0
    if path.is_dir():
        for root, _, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    return total


def models() -> list[dict]:
    from algorithms.people_detector import actors
    from algorithms.locator import locator
    from algorithms.waste_detector import waste
    from wastewatch.engine import privacy
    from algorithms.hybrid import hybrid as events
    from algorithms.svm import svm as SVM
    from algorithms.mlp import mlp as MLP
    from algorithms.common.metrics import save_report
    from algorithms.movinet import movinet
    rows = [("svm", SVM.SVM_PATH, "Optical flow (320 features) + RBF SVM"),
            ("mlp", MLP.MLP_PATH, "Motion/scene-change features (528) + MLP"),
            ("movinet_clip", movinet.CLIP_PATH, "MoViNet-A0, 24 frames over the whole video"),
            ("movinet_window", movinet.WINDOW_PATH, "MoViNet-A0, sliding 3 s windows"),
            ("hybrid_stacker", events.STACKER_PATH, "Logistic stacker over the four scores"),
            ("waste_yolo", waste.TRAINED_PATH, "YOLOv8s trained on TACO (catalogue classes)"),
            ("yolo_world", waste.WORLD_PATH, "YOLO-World v2 (open vocabulary, not fine-tuned)"),
            ("actors", actors.MODEL_PATH, "YOLOv8n COCO (people and vehicles)"),
            ("locator_scorer", locator.MODEL_PATH, "Logistic scorer for object tracks (needs labels)"),
            ("face_detector", privacy.YUNET_PATH, "YuNet face detector (optional privacy layer)")]
    return [dict(id=i, description=d, present=p.is_file(), size_mb=round(p.stat().st_size / 2**20, 2) if p.is_file() else None)
            for i, p, d in rows]


def diagnostics() -> dict:
    import torch
    from wastewatch import db, jobs
    from wastewatch.engine import privacy
    disk = shutil.disk_usage(config.HOME if config.HOME.exists() else config.V4_ROOT)
    return dict(
        version=__version__, engine_version=config.ENGINE_VERSION, python=platform.python_version(),
        platform=platform.platform(), torch=torch.__version__, device=config.device(),
        cuda=torch.cuda.is_available(), resources=resources(), models=models(),
        privacy=dict(head_masking=True, face_detector=privacy.face_detector_available()),
        database=dict(path=config.DB_PATH.name, schema_version=db.one("PRAGMA user_version")["user_version"],
                      size_mb=round(config.DB_PATH.stat().st_size / 2**20, 2) if config.DB_PATH.exists() else 0),
        storage=dict(evidence_mb=round(_size(config.INCIDENTS) / 2**20, 1), uploads_mb=round(_size(config.UPLOADS) / 2**20, 1),
                     disk_free_gb=round(disk.free / 2**30, 1)),
        queue=jobs.queue_stats())
