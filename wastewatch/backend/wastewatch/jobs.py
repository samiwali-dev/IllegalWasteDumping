"""Background analysis jobs.

One worker thread runs analyses one at a time (a single 8 GB GPU: two at once slow both down
~40x, see README). Jobs live in the `analyses` table, so they survive a restart:
* a job left 'running' by a crash is put back in the queue (up to MAX_ATTEMPTS, then 'failed');
* 'queued' jobs are picked up again on start-up.
Progress and stage are written to the database as the engine reports them; the API only reads.
Cancellation is written to the database (status 'cancelled'), and the engine reads it between frames
and between stages. The database is shared, so a cancel sent to any server process reaches the job.
Only ONE worker runs across all server processes on the same data folder: each process tries to take
data/worker.lock, and a process that cannot get it waits in standby (two workers would run two analyses
on the GPU at once, and each would slow the other down).
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

from wastewatch import config, db, settings_store

MAX_ATTEMPTS = 3
_wake = threading.Event()
_thread: threading.Thread | None = None
_stop = threading.Event()
_lock_file = None          # open handle while this process holds data/worker.lock


def _take_worker_lock() -> bool:
    """Non-blocking OS lock on data/worker.lock; released by the OS if the process dies."""
    global _lock_file
    if _lock_file is not None:
        return True
    config.HOME.mkdir(parents=True, exist_ok=True)
    f = open(config.HOME / "worker.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return False
    _lock_file = f
    return True


def _release_worker_lock():
    global _lock_file
    if _lock_file is None:
        return
    try:
        if os.name == "nt":
            import msvcrt
            _lock_file.seek(0)
            msvcrt.locking(_lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(_lock_file.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    _lock_file.close()
    _lock_file = None


def new_id() -> str:
    return "AN-" + uuid.uuid4().hex[:10].upper()


def source_for(con, name: str, kind: str, zone: str = "") -> int:
    row = con.execute("SELECT id FROM sources WHERE name = ? AND kind = ?", (name, kind)).fetchone()
    if row:
        return row["id"]
    return con.execute("INSERT INTO sources (name, kind, zone, created_at) VALUES (?, ?, ?, ?)",
                       (name, kind, zone, db.now())).lastrowid


def submit(video_path: Path, video_name: str, mode: str, models, user_id, kind: str = "upload",
           source_name: str | None = None, zone: str = "", delete_video: bool = False) -> dict:
    if mode not in settings_store.MODES:
        raise ValueError(f"mode must be one of {settings_store.MODES}")
    aid = new_id()
    with db.tx() as con:
        sid = source_for(con, source_name or ("Uploads" if kind == "upload" else "MIVIA validation samples"), kind, zone)
        con.execute("INSERT INTO analyses (id, source_id, video_name, video_path, mode, models, status, stage, delete_video, "
                    "created_by, created_at) VALUES (?, ?, ?, ?, ?, ?, 'queued', 'queued', ?, ?, ?)",
                    (aid, sid, video_name, str(video_path), mode, json.dumps(list(models)), int(delete_video), user_id, db.now()))
    _wake.set()
    return get(aid)


def get(aid: str, with_result: bool = True) -> dict | None:
    row = db.one("SELECT a.*, s.name AS source_name, s.zone FROM analyses a LEFT JOIN sources s ON s.id = a.source_id WHERE a.id = ?", (aid,))
    if row is None:
        return None
    row["models"] = json.loads(row["models"])
    row["result"] = json.loads(row["result"]) if (with_result and row["result"]) else None
    row.pop("video_path", None)
    row["queue_position"] = (db.one("SELECT COUNT(*) AS n FROM analyses WHERE status = 'queued' AND created_at <= ?",
                                    (row["created_at"],))["n"] if row["status"] == "queued" else 0)
    return row


def history(limit: int = 50, offset: int = 0) -> list[dict]:
    rows = db.query("SELECT a.id, a.video_name, a.mode, a.status, a.stage, a.progress, a.error, a.created_at, a.finished_at, "
                    "s.name AS source_name, json_extract(a.result, '$.decision') AS decision, "
                    "json_extract(a.result, '$.video.duration') AS duration "
                    "FROM analyses a LEFT JOIN sources s ON s.id = a.source_id ORDER BY a.created_at DESC LIMIT ? OFFSET ?",
                    (max(1, min(200, limit)), max(0, offset)))
    for r in rows:
        r["decision"] = json.loads(r["decision"]) if r["decision"] else None
    return rows


def cancel(aid: str) -> bool:
    """Queued or running -> 'cancelled' at once. A running job stops at its next check (between frames
    while decoding, and before each locate / evidence step), in whichever process runs it."""
    with db.tx() as con:
        n = con.execute("UPDATE analyses SET status = 'cancelled', stage = 'cancelled', finished_at = ? "
                        "WHERE id = ? AND status IN ('queued', 'running')", (db.now(), aid)).rowcount
    return bool(n)


def _cancel_check(aid: str, every_s: float = 0.5):
    """`cancelled()` for the engine: reads the job's status from the database at most every `every_s`."""
    state = {"t": 0.0, "v": False}

    def cancelled() -> bool:
        now = time.monotonic()
        if not state["v"] and now - state["t"] >= every_s:
            state["t"] = now
            row = db.one("SELECT status FROM analyses WHERE id = ?", (aid,))
            state["v"] = row is None or row["status"] == "cancelled"
        return state["v"]
    return cancelled


def video_path(aid: str) -> Path | None:
    row = db.one("SELECT video_path FROM analyses WHERE id = ?", (aid,))
    p = Path(row["video_path"]) if row and row["video_path"] else None
    return p if p and p.is_file() else None


def _update(aid, only_if_running: bool = True, **fields):
    """Write a running job's fields. A job that was cancelled meanwhile is left as it is."""
    sets = ", ".join(f"{k} = ?" for k in fields)
    where = " AND status = 'running'" if only_if_running else ""
    with db.tx() as con:
        con.execute(f"UPDATE analyses SET {sets} WHERE id = ?{where}", list(fields.values()) + [aid])


def recover():
    """Start-up: requeue jobs interrupted by a crash/restart, fail those that keep crashing."""
    with db.tx() as con:
        con.execute("UPDATE analyses SET status = 'failed', stage = 'failed', error = 'Interrupted too many times', finished_at = ? "
                    "WHERE status = 'running' AND attempts >= ?", (db.now(), MAX_ATTEMPTS))
        con.execute("UPDATE analyses SET status = 'queued', stage = 'requeued', progress = 0 WHERE status = 'running'")


def _next() -> dict | None:
    with db.tx() as con:
        row = con.execute("SELECT * FROM analyses WHERE status = 'queued' ORDER BY created_at LIMIT 1").fetchone()
        if row is None:
            return None
        con.execute("UPDATE analyses SET status = 'running', stage = 'starting', started_at = ?, attempts = attempts + 1 WHERE id = ?",
                    (db.now(), row["id"]))
        return dict(row)


def run_one(job: dict):
    from wastewatch.engine import analysis, timeline
    aid = job["id"]
    last = {"p": -1.0}

    def progress(fraction, stage):
        if fraction - last["p"] >= 0.01 or stage != last.get("s"):
            last.update(p=fraction, s=stage)
            _update(aid, progress=round(float(fraction), 3), stage=stage)

    source = db.one("SELECT * FROM sources WHERE id = ?", (job["source_id"],))
    try:
        result = analysis.run(job["video_path"], analysis_id=aid, mode=job["mode"], models=json.loads(job["models"]),
                              source=source, progress=progress, cancelled=_cancel_check(aid))
        _update(aid, status="done", stage="done", progress=1.0, result=json.dumps(result, ensure_ascii=False), finished_at=db.now(), error=None)
    except timeline.Cancelled:
        _update(aid, only_if_running=False, status="cancelled", stage="cancelled", finished_at=db.now())
    except Exception as exc:
        traceback.print_exc()
        _update(aid, status="failed", stage="failed", error=str(exc)[:500], finished_at=db.now())
    finally:
        if job["delete_video"] and not settings_store.get("privacy.keep_uploaded_videos"):
            shutil.rmtree(Path(job["video_path"]).parent, ignore_errors=True)
            with db.tx() as con:
                con.execute("UPDATE analyses SET video_path = NULL WHERE id = ?", (aid,))


def _loop():
    recovered = False
    while not _stop.is_set():
        if not _take_worker_lock():          # another server process is the worker: stand by
            _stop.wait(timeout=5)
            continue
        if not recovered:                    # only the worker may requeue 'running' jobs
            recover()
            recovered = True
        job = _next()
        if job is None:
            _wake.wait(timeout=5)
            _wake.clear()
            continue
        run_one(job)
    _release_worker_lock()


def start():
    global _thread
    if _thread and _thread.is_alive():
        return
    _stop.clear()
    _thread = threading.Thread(target=_loop, name="analysis-worker", daemon=True)
    _thread.start()


def stop():
    _stop.set()
    _wake.set()


def queue_stats() -> dict:
    rows = db.query("SELECT status, COUNT(*) AS n FROM analyses GROUP BY status")
    return {r["status"]: r["n"] for r in rows} | {"worker_alive": bool(_thread and _thread.is_alive()),
                                                  "worker_role": "active" if _lock_file is not None else "standby"}


def upload_dir(aid_hint: str | None = None) -> Path:
    d = config.UPLOADS / (aid_hint or uuid.uuid4().hex)
    d.mkdir(parents=True, exist_ok=True)
    return d
