"""Dataset statistics and real training jobs.

Training runs the project's own scripts as separate processes (never inside the API server), one
at a time, with their console output saved to a log the page can read. Only whitelisted commands
can be started; there is no simulated progress: the page shows the script's real log lines.
The official test evaluation is deliberately NOT in the whitelist (it must stay a one-time,
deliberate run from a terminal).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import uuid
from collections import Counter

import numpy as np

from wastewatch import config, db, labels, protocol

JOBS = {
    "hybrid": dict(args=["training/train_hybrid.py"], title="Hybrid stacker (validation CV)", minutes="< 1", gpu=False),
    "locator": dict(args=["training/train_locator.py"], title="Release-locator scorer (needs labels)", minutes="5-30", gpu=True),
    "classic": dict(args=["training/train_whether.py", "classic"], title="SVM + MLP", minutes="5-10", gpu=False),
    "clip": dict(args=["training/train_whether.py", "clip"], title="MoViNet clip model", minutes="20-40", gpu=True),
    "window": dict(args=["training/train_whether.py", "window"], title="MoViNet window model", minutes="40-90", gpu=True),
    "fusion": dict(args=["training/train_whether.py", "fusion"], title="Averaging fusion rule (legacy)", minutes="< 1", gpu=False),
    "waste_yolo": dict(args=["training/train_waste_yolo.py"], title="Waste detector (YOLOv8s on TACO)", minutes="45-60", gpu=True),
    "benchmark": dict(args=["evaluation/benchmark_modes.py"], title="Timeline coverage benchmark (validation)", minutes="10-25", gpu=True),
}
LOG_DIR = config.HOME / "training_logs"
_lock = threading.Lock()
_running: dict = {}


def start(job: str, user_id) -> dict:
    if job not in JOBS:
        raise ValueError(f"Unknown job. Allowed: {sorted(JOBS)}")
    with _lock:
        if _running.get("proc") and _running["proc"].poll() is None:
            raise RuntimeError(f"Training job '{_running['job']}' is still running")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        jid = f"TR-{uuid.uuid4().hex[:8].upper()}"
        log = (LOG_DIR / f"{jid}.log").open("w", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, "-u", *JOBS[job]["args"]], cwd=config.V4_ROOT, stdout=log,
                                stderr=subprocess.STDOUT, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        _running.update(job=job, id=jid, proc=proc, started=db.now(), log=log)
    db.audit(user_id, "training.start", job, dict(id=jid))
    return status()


def status() -> dict:
    with _lock:
        if not _running:
            return dict(state="idle")
        code = _running["proc"].poll()
        if code is not None and not _running["log"].closed:
            _running["log"].close()
        state = "running" if code is None else ("succeeded" if code == 0 else "failed")
        path = LOG_DIR / f"{_running['id']}.log"
        tail = path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:] if path.is_file() else []
        return dict(state=state, id=_running["id"], job=_running["job"], title=JOBS[_running["job"]]["title"],
                    started=_running["started"], exit_code=code, log_tail=tail)


def stop(user_id) -> bool:
    with _lock:
        if _running.get("proc") and _running["proc"].poll() is None:
            _running["proc"].terminate()
            db.audit(user_id, "training.stop", _running["job"])
            return True
    return False


def catalogue() -> list[dict]:
    return [dict(id=k, title=v["title"], minutes=v["minutes"], gpu=v["gpu"]) for k, v in JOBS.items()]


def dataset_overview() -> dict:
    fit, val = protocol.fit_videos(), protocol.validation_videos()

    def describe(videos):
        d = np.array([v.duration for v in videos]) if videos else np.zeros(1)
        events = [v.event_time for v in videos if v.label and v.event_time is not None]
        return dict(videos=len(videos), dumping=sum(v.label for v in videos), normal=sum(1 - v.label for v in videos),
                    duration_s=dict(min=round(float(d.min()), 1), median=round(float(np.median(d)), 1), max=round(float(d.max()), 1),
                                    total_min=round(float(d.sum()) / 60, 1)),
                    event_time_labelled=len(events),
                    fps=dict(Counter(round(v.fps) for v in videos).most_common(5)))

    lab = labels.all_labels()
    taco = config.TACO / "report.json"
    taco_rep = json.loads(taco.read_text(encoding="utf-8")) if taco.is_file() else None
    cleaning = config.V4_ROOT / "reports" / "history" / "data_cleaning_summary.json"
    return dict(
        mivia=dict(name="MIVIA-IWDD 500", task="Video classification (dumping / normal) + one event timestamp per dumping video",
                   splits=dict(fit=describe(fit), validation=describe(val),
                               test=dict(videos=len(protocol.test_ids()), note="labels never read by development code")),
                   split_rule="Stratified by label, seed 42, by video (no frame of one video in two splits)",
                   annotations="Binary label + one timestamp; no object boxes, no action sub-classes (throw / drop / pick up), no bins"),
        labels_v4=dict(labelled=len(lab), visible=sum(1 for r in lab.values() if r["visible"]),
                       target=sum(v.label for v in fit + val), by_split=dict(Counter(r["split"] for r in lab.values()))),
        taco=taco_rep and dict(name="TACO (pedropro/TACO)", images=taco_rep["images_used"], failed=taco_rep["images_failed"],
                               train=taco_rep["train_images"], val=taco_rep["val_images"], classes=taco_rep["classes"],
                               boxes={split: dict(sorted(c.items(), key=lambda kv: -kv[1])) for split, c in taco_rep["boxes"].items()},
                               license="CC BY 4.0 (TACO annotations); images from Flickr under their own licences"),
        cleaning=json.loads(cleaning.read_text(encoding="utf-8")) if cleaning.is_file() else None,
        gaps=["No littering-specific action classes (throw, drop, place, pick up, proper disposal) in MIVIA",
              "No object boxes for MIVIA dumping videos yet (labels_v4 empty) -> locator cannot be trained or measured",
              "No waste-bin / overflowing-bin annotations in any local dataset",
              "TACO is close-up photography, not surveillance viewpoints",
              "No Hajj/Makkah footage; crowd density far below Mina/Arafat conditions"])
