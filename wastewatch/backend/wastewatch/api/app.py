"""WasteWatch platform API (FastAPI) and website server.

Run:  python -m uvicorn wastewatch.api.app:app --app-dir wastewatch/backend --host 0.0.0.0 --port 8100 --proxy-headers
Docs: /api/docs (OpenAPI, generated from these routes)

Access: public = health, catalogue, model reports, dataset overview. Everything else needs a
session token (Authorization: Bearer ...; WebSockets: ?token=...). Roles: viewer < reviewer < admin.
Official MIVIA test videos are refused on every route (403) before anything else is checked.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from wastewatch import __version__, config, db, external, incidents, jobs, labels, protocol, security, settings_store
from wastewatch.api.limits import BodyLimit

log = logging.getLogger("wastewatch.api")

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}


def _retention_loop():
    while True:
        try:
            incidents.purge_older_than(settings_store.get("privacy.retention_days"))
        except Exception as exc:  # keep the loop alive; the next run retries
            print("retention:", exc)
        time.sleep(6 * 3600)


@asynccontextmanager
async def lifespan(_app):
    db.migrate()
    security.ensure_initial_admin()
    jobs.start()
    threading.Thread(target=_retention_loop, name="retention", daemon=True).start()
    yield
    jobs.stop()


app = FastAPI(title="WasteWatch", version=__version__, lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(BodyLimit)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                   allow_headers=["*"])


@app.middleware("http")
async def no_stale_shell(request: Request, call_next):
    """The app shell (index.html) must be revalidated so a rebuilt bundle is picked up; the bundle
    files themselves have content hashes. API responses are never cached (they carry private data)."""
    response = await call_next(request)
    if request.url.path.startswith("/api/") and not request.url.path.startswith("/api/media/"):
        response.headers.setdefault("Cache-Control", "no-store")
    elif response.headers.get("content-type", "").startswith("text/html"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# ================================================================== auth helpers

def _token(authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


_LOOPBACK = ("127.0.0.1", "::1")
_LOCAL_NAMES = ("localhost", "127.0.0.1", "[::1]")
_PROXY_HEADERS = ("x-forwarded-for", "x-forwarded-host", "forwarded", "x-real-ip", "cf-connecting-ip")


def _hostname(value: str) -> str:
    """'localhost:8000' -> 'localhost', '[::1]:8000' -> '[::1]'."""
    value = value.strip().lower()
    if value.startswith("["):
        return value[: value.find("]") + 1]
    return value.split(":", 1)[0]


def is_local(conn) -> bool:
    """True only for a request made on this computer to this computer: loopback peer, no proxy
    headers (so the Cloudflare tunnel and any reverse proxy are excluded), a localhost Host header
    (blocks DNS rebinding) and, if the browser sent an Origin, a localhost one (blocks other websites
    calling the API from the user's own browser)."""
    if not config.LOCAL_NO_LOGIN or conn.client is None or conn.client.host not in _LOOPBACK:
        return False
    h = conn.headers
    if any(name in h for name in _PROXY_HEADERS):
        return False
    if _hostname(h.get("host", "")) not in _LOCAL_NAMES:
        return False
    origin = h.get("origin")
    if origin is not None:
        rest = origin.lower().split("://", 1)
        if len(rest) != 2 or rest[0] not in ("http", "https") or _hostname(rest[1]) not in _LOCAL_NAMES:
            return False
    return True


def _local_admin() -> dict | None:
    user = security.public_user(db.one("SELECT * FROM users WHERE role = 'admin' AND active = 1 ORDER BY id LIMIT 1"))
    if user:
        user["local"] = True
    return user


def current_user(request: Request, authorization: str | None = Header(default=None)) -> dict | None:
    user = security.user_for_token(_token(authorization))
    if user is None and is_local(request):
        user = _local_admin()
    return user


def need(role: str):
    def dep(user: dict | None = Depends(current_user)):
        if user is None:
            raise HTTPException(401, "Sign in required")
        if not security.allowed(user, role):
            raise HTTPException(403, f"Requires the {role} role")
        return user
    return dep


VIEWER, REVIEWER, ADMIN = need("viewer"), need("reviewer"), need("admin")


def _dev_video(video_id: str, *splits: str) -> protocol.Video:
    """Every route that takes a video ID goes through here: test videos are refused."""
    try:
        return protocol.require(video_id, *splits)
    except protocol.ProtocolError as exc:
        raise HTTPException(status_code=403 if protocol.is_test(video_id) else 404, detail=str(exc)) from exc


# ================================================================== public

@app.get("/api/health")
def health():
    from algorithms.waste_detector import waste
    from algorithms.locator import locator
    from algorithms.hybrid import hybrid as events
    from algorithms.svm import svm as SVM
    from algorithms.mlp import mlp as MLP
    from algorithms.common.metrics import save_report
    from algorithms.movinet import movinet
    present = {name: path.is_file() for name, path in (("svm", SVM.SVM_PATH), ("mlp", MLP.MLP_PATH),
                                                        ("movinet_clip", movinet.CLIP_PATH), ("movinet_window", movinet.WINDOW_PATH),
                                                        ("hybrid_stacker", events.STACKER_PATH))}
    return dict(status="ok", version=__version__, engine_version=config.ENGINE_VERSION, device=config.device(), models=present,
                waste_detector=waste.TRAINED_PATH.is_file(), locator_trained=locator.MODEL_PATH.is_file(),
                queue=jobs.queue_stats())


@app.get("/api/catalog")
def catalog():
    from wastewatch.waste.catalog import BINS, CATALOG
    from wastewatch.waste.taco_map import detector_classes
    trained = set(detector_classes())
    return dict(bins=BINS, items=[dict({k: v for k, v in i.items() if k != "prompts"},
                                       support="trained" if i["id"] in trained else "open_vocabulary") for i in CATALOG],
                note="'trained': learned from TACO boxes and measured; 'open_vocabulary': YOLO-World prompt, not evaluated.")


@app.get("/api/evaluation")
def evaluation():
    from wastewatch import evaluation_store
    return evaluation_store.all_reports()


@app.get("/api/datasets")
def datasets():
    from wastewatch import training_jobs
    return training_jobs.dataset_overview()


# ================================================================== accounts

class LoginIn(BaseModel):
    username: str = Field(max_length=60)
    password: str = Field(max_length=200)


@app.post("/api/auth/login")
async def login(body: LoginIn, request: Request):
    try:
        client = request.client.host if request.client else ""
        token, user = await run_in_threadpool(security.login, body.username, body.password, client)
    except security.TooManyAttempts as exc:
        raise HTTPException(429, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(401, str(exc)) from exc
    db.audit(user["id"], "auth.login")
    return dict(token=token, user=user, expires_hours=security.SESSION_HOURS)


@app.post("/api/auth/logout")
def logout(authorization: str | None = Header(default=None)):
    if t := _token(authorization):
        security.logout(t)
    return dict(ok=True)


@app.get("/api/auth/me")
def me(user=Depends(VIEWER)):
    return user


class PasswordIn(BaseModel):
    current: str = Field(max_length=200)
    new: str = Field(max_length=200)


@app.post("/api/auth/password")
def change_password(body: PasswordIn, user=Depends(VIEWER)):
    row = db.one("SELECT password_hash FROM users WHERE id = ?", (user["id"],))
    if not security.verify_password(body.current, row["password_hash"]):
        raise HTTPException(403, "Current password is wrong")
    try:
        security.validate_password(body.new)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    with db.tx() as con:
        con.execute("UPDATE users SET password_hash = ? WHERE id = ?", (security.hash_password(body.new), user["id"]))
        con.execute("DELETE FROM sessions WHERE user_id = ?", (user["id"],))
    db.audit(user["id"], "auth.password_changed")
    return dict(ok=True, note="All sessions were signed out; sign in again.")


class UserIn(BaseModel):
    username: str = Field(max_length=40)
    password: str = Field(max_length=200)
    role: str
    display_name: str = Field(default="", max_length=80)


@app.get("/api/users")
def users(_=Depends(ADMIN)):
    return [security.public_user(r) for r in db.query("SELECT * FROM users ORDER BY id")]


@app.post("/api/users")
def create_user(body: UserIn, admin=Depends(ADMIN)):
    try:
        u = security.create_user(body.username, body.password, body.role, body.display_name)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    db.audit(admin["id"], "user.create", u["username"], dict(role=u["role"]))
    return u


class UserPatch(BaseModel):
    role: str | None = None
    active: bool | None = None


@app.patch("/api/users/{user_id}")
def patch_user(user_id: int, body: UserPatch, admin=Depends(ADMIN)):
    if user_id == admin["id"] and (body.active is False or (body.role and body.role != "admin")):
        raise HTTPException(422, "You cannot demote or deactivate your own account")
    if body.role and body.role not in security.ROLES:
        raise HTTPException(422, "Unknown role")
    with db.tx() as con:
        if body.role:
            con.execute("UPDATE users SET role = ? WHERE id = ?", (body.role, user_id))
        if body.active is not None:
            con.execute("UPDATE users SET active = ? WHERE id = ?", (int(body.active), user_id))
            if not body.active:
                con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
    db.audit(admin["id"], "user.update", str(user_id), body.model_dump(exclude_none=True))
    return security.public_user(db.one("SELECT * FROM users WHERE id = ?", (user_id,)))


@app.get("/api/audit")
def audit_log(limit: int = 100, _=Depends(ADMIN)):
    return db.query("SELECT a.*, u.username FROM audit_log a LEFT JOIN users u ON u.id = a.user_id ORDER BY a.id DESC LIMIT ?",
                    (max(1, min(500, limit)),))


# ================================================================== analyses (background jobs)

def _models_arg(models: str | list | None):
    from wastewatch.engine.analysis import ALL_MODELS
    if not models or models == "all":
        return ALL_MODELS
    items = models.split(",") if isinstance(models, str) else models
    chosen = tuple(m for m in items if m in ALL_MODELS)
    if not chosen:
        raise HTTPException(422, f"models must be 'all' or a list of {ALL_MODELS}")
    return chosen


def _looks_like_video(path: Path) -> bool:
    """Container signatures: MP4/MOV/3GP (ftyp, also moov/mdat/free/wide first), AVI (RIFF....AVI ),
    Matroska/WebM (EBML), MPEG-PS, MPEG-TS (0x47 sync every 188 bytes), ASF/WMV, FLV."""
    with path.open("rb") as f:
        head = f.read(4096)
    if len(head) < 12:
        return False
    if head[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip"):
        return True
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return True
    if head[:4] == bytes.fromhex("1A45DFA3") or head[:4] == bytes.fromhex("000001BA") or head[:3] == b"FLV":
        return True
    if head[:16] == bytes.fromhex("3026B2758E66CF11A6D900AA0062CE6C"):
        return True
    return len(head) >= 377 and head[0] == 0x47 and head[188] == 0x47 and head[376] == 0x47


@app.post("/api/analyses")
async def submit_upload(video: UploadFile = File(...), mode: str = Form("balanced"), models: str = Form("all"),
                        source_name: str = Form(""), zone: str = Form(""), user=Depends(REVIEWER)):
    name = Path(video.filename or "upload.mp4").name[:120]
    suffix = Path(name).suffix.lower() or ".mp4"
    if suffix not in VIDEO_TYPES:
        raise HTTPException(415, f"Unsupported video type {suffix}. Supported: {sorted(VIDEO_TYPES)}")
    if mode not in settings_store.MODES:
        raise HTTPException(422, f"mode must be one of {settings_store.MODES}")
    chosen = _models_arg(models)              # validate everything before writing to disk
    folder = jobs.upload_dir()
    path = folder / f"video{suffix}"
    import shutil
    try:
        with path.open("wb") as out:
            while chunk := await video.read(1 << 20):
                out.write(chunk)
        # The decoder picks the format from the CONTENT, so a text playlist named .mp4 could make it read other
        # local files. Accept only real video containers, by their signature.
        if not _looks_like_video(path):
            raise HTTPException(415, "The file content is not a supported video container")
        cap = cv2.VideoCapture(str(path))     # validate before queueing: refuse files that are not decodable video
        ok = cap.isOpened() and cap.grab()
        cap.release()
        if not ok:
            raise HTTPException(422, "The file is not a readable video (corrupted or unsupported codec)")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    job = jobs.submit(path, name, mode, chosen, user["id"], "upload", source_name.strip()[:80] or None,
                      zone.strip()[:80], delete_video=True)
    db.audit(user["id"], "analysis.submit", job["id"], dict(video=name, mode=mode))
    return job


class SampleIn(BaseModel):
    video_id: str
    mode: str = "balanced"
    models: list[str] | None = None


@app.post("/api/analyses/sample")
def submit_sample(body: SampleIn, user=Depends(REVIEWER)):
    v = _dev_video(body.video_id, "validation")
    if body.mode not in settings_store.MODES:
        raise HTTPException(422, f"mode must be one of {settings_store.MODES}")
    job = jobs.submit(v.path, v.video_id, body.mode, _models_arg(body.models), user["id"], "sample")
    db.audit(user["id"], "analysis.submit", job["id"], dict(video=v.video_id, mode=body.mode))
    return job


@app.post("/api/analyze/sample")
def legacy_sample(body: SampleIn, user=Depends(REVIEWER)):
    """Old route name: now queues a background job like /api/analyses/sample."""
    return submit_sample(body, user)


@app.get("/api/analyses")
def analyses(limit: int = 50, offset: int = 0, _=Depends(VIEWER)):
    return jobs.history(limit, offset)


def _analysis(aid: str) -> dict:
    a = jobs.get(aid)
    if a is None:
        raise HTTPException(404, "Analysis not found")
    return a


@app.get("/api/analyses/{aid}")
def analysis(aid: str, _=Depends(VIEWER)):
    a = _analysis(aid)
    if a["result"]:
        for e in a["result"].get("events", []):
            if e.get("incident_id"):
                inc = incidents.get(e["incident_id"])
                e["media"] = inc["media"] if inc else {}
                e["status"] = inc["status"] if inc else None
    a["video_url"] = _video_url(a)
    return a


def _video_url(a: dict) -> str | None:
    if a.get("source_name") == "MIVIA validation samples":
        return security.sign(f"/api/media/samples/{a['video_name']}")
    return security.sign(f"/api/media/analyses/{a['id']}/video") if jobs.video_path(a["id"]) else None


@app.post("/api/analyses/{aid}/cancel")
def cancel(aid: str, user=Depends(REVIEWER)):
    if not jobs.cancel(aid):
        raise HTTPException(409, "Only queued or running analyses can be cancelled")
    db.audit(user["id"], "analysis.cancel", aid)
    return dict(ok=True)


@app.get("/api/analyses/{aid}/export.{fmt}")
def export_analysis(aid: str, fmt: str, _=Depends(VIEWER)):
    from wastewatch.reporting import exports
    a = _analysis(aid)
    if not a["result"]:
        raise HTTPException(409, "The analysis has no result yet")
    if fmt == "json":
        return Response(exports.json_bytes(a), media_type="application/json", headers=_attach(f"{aid}.json"))
    if fmt == "csv":
        return Response(exports.analysis_events_csv(a["result"]), media_type="text/csv", headers=_attach(f"{aid}_events.csv"))
    if fmt == "pdf":
        return Response(exports.analysis_pdf(a), media_type="application/pdf", headers=_attach(f"{aid}.pdf"))
    raise HTTPException(404, "Format must be json, csv or pdf")


def _attach(name):
    return {"Content-Disposition": f'attachment; filename="{name}"'}


# ================================================================== samples (validation videos only)

@app.get("/api/samples")
def samples(_=Depends(VIEWER)):
    """Demo videos = validation videos (never the official test set)."""
    return dict(split="validation", samples=[dict(video_id=v.video_id, label=v.label, duration=v.duration,
                                                  video_url=security.sign(f"/api/media/samples/{v.video_id}"))
                                             for v in protocol.validation_videos()])


@app.get("/api/samples/{video_id}/video")
def sample_video(video_id: str, user=Depends(current_user)):
    v = _dev_video(video_id, "validation")
    if user is None:
        raise HTTPException(401, "Sign in required")
    return FileResponse(v.path, media_type="video/mp4")


# ================================================================== signed media (img/video tags)

def _check_media(request: Request, exp: int, sig: str):
    if not security.check_signature(request.url.path, exp, sig):
        raise HTTPException(403, "Link expired or invalid")


@app.get("/api/media/incidents/{iid}/{name}")
def media_incident(iid: str, name: str, request: Request, exp: int = 0, sig: str = ""):
    _check_media(request, exp, sig)
    root = config.INCIDENTS.resolve()
    path = (root / Path(iid).name / Path(name).name).resolve()
    if path.parent.parent != root or not path.is_file() or path.suffix not in (".jpg", ".webm", ".mp4"):
        raise HTTPException(404, "Not found")
    kind = {".jpg": "image/jpeg", ".webm": "video/webm", ".mp4": "video/mp4"}[path.suffix]
    return FileResponse(path, media_type=kind)


@app.get("/api/media/samples/{video_id}")
def media_sample(video_id: str, request: Request, exp: int = 0, sig: str = ""):
    v = _dev_video(video_id, "validation")
    _check_media(request, exp, sig)
    return FileResponse(v.path, media_type="video/mp4")


@app.get("/api/media/analyses/{aid}/video")
def media_analysis_video(aid: str, request: Request, exp: int = 0, sig: str = ""):
    _check_media(request, exp, sig)
    p = jobs.video_path(aid)
    if p is None:
        raise HTTPException(404, "The original video was not kept (see privacy settings)")
    return FileResponse(p)


# ================================================================== incidents

def _search_args(status, item_id, source, origin, q, date_from, date_to, min_confidence, unique):
    return dict(status=status, item_id=item_id, source=source, origin=origin, q=q, date_from=date_from, date_to=date_to,
                min_confidence=min_confidence, include_duplicates=not unique)


@app.get("/api/incidents")
def list_incidents(status: str | None = None, item_id: str | None = None, source: str | None = None, origin: str | None = None,
                   q: str | None = Query(default=None, max_length=80), date_from: str | None = None, date_to: str | None = None,
                   min_confidence: float | None = None, unique: bool = False, sort: str = "newest", page: int = 1,
                   per_page: int = 20, _=Depends(VIEWER)):
    return incidents.search(sort=sort, page=page, per_page=per_page,
                            **_search_args(status, item_id, source, origin, q, date_from, date_to, min_confidence, unique))


@app.get("/api/incidents/export.{fmt}")
def export_incidents(fmt: str, status: str | None = None, item_id: str | None = None, source: str | None = None,
                     origin: str | None = None, q: str | None = None, date_from: str | None = None, date_to: str | None = None,
                     min_confidence: float | None = None, unique: bool = False, _=Depends(VIEWER)):
    from wastewatch.reporting import exports
    rows, page = [], 1
    while True:
        part = incidents.search(page=page, per_page=100, **_search_args(status, item_id, source, origin, q, date_from, date_to,
                                                                        min_confidence, unique))
        rows += part["items"]
        if len(rows) >= part["total"] or not part["items"]:
            break
        page += 1
    for r in rows:
        r.pop("media", None)
    if fmt == "csv":
        return Response(exports.incidents_csv(rows), media_type="text/csv", headers=_attach("incidents.csv"))
    if fmt == "json":
        return Response(exports.json_bytes(rows), media_type="application/json", headers=_attach("incidents.json"))
    raise HTTPException(404, "Format must be csv or json")


@app.get("/api/incidents/{iid}")
def get_incident(iid: str, _=Depends(VIEWER)):
    inc = incidents.get(iid)
    if inc is None:
        raise HTTPException(404, "Incident not found")
    inc["history"] = incidents.history(iid)
    if inc.get("analysis_id"):
        a = jobs.get(inc["analysis_id"], with_result=False)
        inc["video_url"] = _video_url(a) if a else None
    return inc


class ReviewIn(BaseModel):
    status: str
    note: str = Field(default="", max_length=1000)
    corrected_item_id: str | None = None
    corrected_interpretation: str | None = None


@app.post("/api/incidents/{iid}/review")
def review_incident(iid: str, body: ReviewIn, user=Depends(REVIEWER)):
    try:
        return incidents.review(iid, user, body.status, body.note, body.corrected_item_id, body.corrected_interpretation)
    except KeyError as exc:
        raise HTTPException(404, "Incident not found") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/api/incidents/{iid}")
def delete_incident(iid: str, user=Depends(ADMIN)):
    if not incidents.delete(iid, user):
        raise HTTPException(404, "Incident not found")
    return dict(ok=True)


@app.get("/api/incidents/{iid}/report.pdf")
def incident_report(iid: str, _=Depends(VIEWER)):
    from wastewatch.reporting import exports
    inc = incidents.get(iid)
    if inc is None:
        raise HTTPException(404, "Incident not found")
    return Response(exports.incident_pdf(inc, incidents.history(iid)), media_type="application/pdf", headers=_attach(f"{iid}.pdf"))


@app.get("/api/feedback/verified")
def verified_feedback(_=Depends(ADMIN)):
    """Human-verified decisions for dataset improvement (never used for automatic retraining)."""
    return incidents.verified_feedback()


# ================================================================== analytics and reports

@app.get("/api/analytics")
def analytics(days: int = Query(default=30, ge=1, le=3650), _=Depends(VIEWER)):
    from wastewatch import analytics as A
    return A.summary(days)


@app.get("/api/reports/period.{fmt}")
def period_report(fmt: str, days: int = Query(default=7, ge=1, le=3650), _=Depends(VIEWER)):
    from wastewatch import analytics as A
    from wastewatch.reporting import exports
    s = A.summary(days)
    if fmt == "pdf":
        return Response(exports.period_pdf(s), media_type="application/pdf", headers=_attach(f"environment_{days}d.pdf"))
    if fmt == "json":
        return Response(exports.json_bytes(s), media_type="application/json", headers=_attach(f"environment_{days}d.json"))
    raise HTTPException(404, "Format must be pdf or json")


@app.get("/api/reports/evaluation.{fmt}")
def evaluation_report(fmt: str):
    from wastewatch import evaluation_store
    from wastewatch.reporting import exports
    reps = evaluation_store.all_reports()
    flat = {r["id"]: r for group in ("classification", "detection", "historical") for r in reps[group]}
    if fmt == "pdf":
        return Response(exports.evaluation_pdf(flat), media_type="application/pdf", headers=_attach("model_evaluation.pdf"))
    if fmt == "json":
        return Response(exports.json_bytes(reps), media_type="application/json", headers=_attach("model_evaluation.json"))
    raise HTTPException(404, "Format must be pdf or json")


# ================================================================== settings and system

@app.get("/api/settings")
def get_settings(_=Depends(VIEWER)):
    return dict(values=settings_store.all_settings(), schema=settings_store.schema())


@app.put("/api/settings")
def put_settings(changes: dict, user=Depends(ADMIN)):
    try:
        values = settings_store.update(changes)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    db.audit(user["id"], "settings.update", None, changes)
    return dict(values=values, schema=settings_store.schema())


@app.get("/api/system")
def system_info(_=Depends(VIEWER)):
    from wastewatch import system
    return system.diagnostics()


@app.get("/api/system/resources")
def system_resources(_=Depends(VIEWER)):
    from wastewatch import system
    return system.resources()


@app.post("/api/system/retention/run")
def run_retention(user=Depends(ADMIN)):
    n = incidents.purge_older_than(settings_store.get("privacy.retention_days"))
    db.audit(user["id"], "retention.run", None, dict(deleted=n))
    return dict(deleted=n)


# ================================================================== training center

@app.get("/api/training")
def training(_=Depends(VIEWER)):
    from wastewatch import training_jobs
    return dict(jobs=training_jobs.catalogue(), current=training_jobs.status())


@app.post("/api/training/{job}")
def start_training(job: str, user=Depends(ADMIN)):
    from wastewatch import training_jobs
    if job == "stop":
        return dict(stopped=training_jobs.stop(user["id"]))
    if jobs.queue_stats().get("running"):
        raise HTTPException(409, "An analysis is running on the GPU; start training when the queue is idle")
    try:
        return training_jobs.start(job, user["id"])
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(409, str(exc)) from exc


# ================================================================== waste photos

class PhotoIn(BaseModel):
    image: str                      # data URI or base64 JPEG/PNG
    confidence: float | None = Field(default=None, gt=0, lt=1)


MAX_IMAGE_PIXELS = 40_000_000


def _decode_image(data: bytes) -> np.ndarray:
    head = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)   # cheap size probe
    if head is not None and head.shape[0] * head.shape[1] * 64 > MAX_IMAGE_PIXELS:
        raise HTTPException(413, "Image dimensions are too large")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(422, "Not a readable image")
    return image


def _classify(image: np.ndarray, confidence: float | None):
    from algorithms.waste_detector import waste
    t = time.perf_counter()
    rows = waste.detect(image, confidence or settings_store.get("waste.min_confidence"))
    ok, jpg = cv2.imencode(".jpg", waste.draw(image, rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dict(backend=waste.backend(), detections=rows, summary=waste.summarize(rows),
                image_size=[image.shape[1], image.shape[0]], seconds=round(time.perf_counter() - t, 3),
                annotated_data_uri="data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode(),
                note="Names and bins are suggestions; a dirty or mixed item may need a different bin.")


@app.post("/api/classify-waste")
async def classify_waste(body: PhotoIn, _=Depends(VIEWER)):
    raw = body.image.split(",", 1)[1] if body.image.startswith("data:") else body.image
    try:
        data = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise HTTPException(422, "Image must be base64 or a data URI") from exc
    return await run_in_threadpool(_classify, _decode_image(data), body.confidence)


# ================================================================== AI laboratory

class LabIn(BaseModel):
    video_id: str


@app.post("/api/lab/features")
async def lab_features(body: LabIn, _=Depends(VIEWER)):
    """What the classical models see for one validation video: sampled frames, an optical-flow picture,
    the 4x4 motion grid per time bin, and each model's score."""
    v = _dev_video(body.video_id, "validation")
    from wastewatch.lab import features_view
    return await run_in_threadpool(features_view, v)


# ================================================================== live camera (browser / phone)

def _ws_user(token: str | None, role: str, ws: WebSocket | None = None) -> dict | None:
    user = security.user_for_token(token)
    if user is None and ws is not None and is_local(ws):
        user = _local_admin()
    return user if security.allowed(user, role) else None


@app.websocket("/api/live")
async def live(ws: WebSocket, token: str | None = None, source_name: str = "Browser camera", zone: str = ""):
    """Client sends binary JPEG frames, each preceded by a text message {"t": seconds}.
    Server sends score / alert / metrics / error messages."""
    from wastewatch.live import LiveSession
    await ws.accept()
    user = _ws_user(token, "reviewer", ws)
    if user is None:
        await ws.send_json(dict(type="error", message="Sign in as a reviewer to use live monitoring"))
        await ws.close(code=4401)
        return
    with db.tx() as con:
        sid = jobs.source_for(con, source_name.strip()[:80] or "Browser camera", "camera", zone.strip()[:80])
    session = LiveSession(source=db.one("SELECT * FROM sources WHERE id = ?", (sid,)))
    db.audit(user["id"], "live.start", source_name)
    t, last_metrics, busy = None, 0.0, False
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                try:
                    t = float(json.loads(msg["text"]).get("t"))
                except (ValueError, TypeError, AttributeError):
                    await ws.send_json(dict(type="error", message="Expected {\"t\": seconds}"))
                continue
            data = msg.get("bytes")
            if data is None or t is None:
                continue
            if len(data) > 3 * 1024 * 1024:
                await ws.send_json(dict(type="error", message="Frame too large"))
                continue
            if busy:                      # backpressure: never queue frames behind a busy model
                session.stats["received"] += 1
                session.stats["dropped"] += 1
                continue
            busy = True
            try:
                outs = await run_in_threadpool(session.add_jpeg, data, t)
            except Exception as exc:          # one bad frame must not end the camera's session
                log.exception("live frame failed")
                outs = [dict(type="error", message=f"Frame not analysed: {type(exc).__name__}")]
            finally:
                busy = False
            for out in outs:
                await ws.send_json(out)
            t = None
            if time.time() - last_metrics > 1.0:
                last_metrics = time.time()
                await ws.send_json(session.metrics())
    except WebSocketDisconnect:
        pass


# ================================================================== server-side streams (IP camera / recorded simulation)

_STREAMS: dict[str, dict] = {}


class StreamIn(BaseModel):
    kind: str = Field(pattern="^(sample|url)$")
    video_id: str | None = None
    url: str | None = Field(default=None, max_length=500)
    name: str = Field(default="", max_length=80)
    zone: str = Field(default="", max_length=80)


def _allowed_stream(url: str) -> bool:
    from urllib.parse import urlparse
    hosts = {h.strip().lower() for h in settings_store.get("live.allowed_stream_hosts").split(",") if h.strip()}
    p = urlparse(url)
    return p.scheme in ("rtsp", "http", "https") and (p.hostname or "").lower() in hosts


@app.post("/api/streams")
def start_stream(body: StreamIn, user=Depends(REVIEWER)):
    import uuid
    from wastewatch.live import LiveSession, StreamMonitor
    if len([s for s in _STREAMS.values() if s["monitor"].state in ("starting", "running", "reconnecting")]) >= 2:
        raise HTTPException(409, "At most two server-side streams at once (one GPU)")
    if body.kind == "sample":
        v = _dev_video(body.video_id or "", "validation")
        target, name = str(v.path), body.name or f"Simulation · {v.video_id}"
    else:
        if not body.url or not _allowed_stream(body.url):
            raise HTTPException(403, "Stream host not authorised. An admin must add it to live.allowed_stream_hosts.")
        target, name = body.url, body.name or "IP camera"
    with db.tx() as con:
        sid = jobs.source_for(con, name, "stream", body.zone)
    session = LiveSession(source=db.one("SELECT * FROM sources WHERE id = ?", (sid,)))
    stream_id = uuid.uuid4().hex[:10]
    _STREAMS[stream_id] = dict(id=stream_id, name=name, kind=body.kind,
                               monitor=StreamMonitor(target, session, realtime=True).start(), session=session)
    db.audit(user["id"], "stream.start", name)
    return dict(id=stream_id, name=name)


@app.get("/api/streams")
def list_streams(_=Depends(VIEWER)):
    return [dict(id=s["id"], name=s["name"], kind=s["kind"], state=s["monitor"].state, error=s["monitor"].error,
                 metrics=s["session"].metrics()) for s in _STREAMS.values()]


@app.delete("/api/streams/{stream_id}")
def stop_stream(stream_id: str, user=Depends(REVIEWER)):
    s = _STREAMS.pop(stream_id, None)
    if s is None:
        raise HTTPException(404, "No such stream")
    s["monitor"].stop()
    db.audit(user["id"], "stream.stop", s["name"])
    return dict(ok=True)


@app.websocket("/api/streams/{stream_id}/ws")
async def stream_ws(ws: WebSocket, stream_id: str, token: str | None = None):
    """Pushes the stream's messages (score / alert / metrics) as JSON and preview frames as binary JPEG."""
    await ws.accept()
    if _ws_user(token, "viewer", ws) is None:
        await ws.send_json(dict(type="error", message="Sign in required")); await ws.close(code=4401); return
    s = _STREAMS.get(stream_id)
    if s is None:
        await ws.send_json(dict(type="error", message="No such stream")); await ws.close(code=4404); return
    mon, seen, last_preview, last_metrics = s["monitor"], 0, None, 0.0
    try:
        while True:
            seen, new = mon.since(seen)
            for m in new:
                await ws.send_json(m)
            if mon.preview is not None and mon.preview is not last_preview:
                last_preview = mon.preview
                await ws.send_bytes(mon.preview)
            if time.time() - last_metrics > 1.0:
                last_metrics = time.time()
                await ws.send_json(dict(s["session"].metrics(), state=mon.state, error=mon.error))
            if mon.state in ("finished", "failed", "stopped") and not new:
                await ws.send_json(dict(type="state", state=mon.state, error=mon.error))
                break
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass


# ================================================================== labelling (fit/validation only)

def _label_set(dataset: str) -> str:
    if dataset != "mivia" and dataset not in external.SETS:
        raise HTTPException(404, "Unknown dataset")
    return dataset


def _ext_video(dataset: str, video_id: str) -> "external.ExtVideo":
    try:
        return external.require(dataset, video_id)
    except external.UnknownVideo as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/labels/sets")
def label_sets(_=Depends(REVIEWER)):
    """MIVIA (fit/validation dumping videos) and the outside test sets (only to test, never to train)."""
    return dict(sets=[dict(id="mivia", title="MIVIA-IWDD: fit + validation dumping videos", test_only=False)]
                + [dict(id=k, title=v["title"], test_only=True, available=bool(external.videos(k)))
                   for k, v in external.SETS.items()])


@app.get("/api/labels/videos")
def label_videos(dataset: str = "mivia", _=Depends(REVIEWER)):
    """Dumping videos to label: validation first (needed to measure), then fit. Or an outside test set."""
    if _label_set(dataset) != "mivia":
        done = labels.all_external(dataset)
        vids = external.videos(dataset)
        return dict(dataset=dataset, total=len(vids), labelled=sum(v.video_id in done for v in vids),
                    videos=[dict(video_id=v.video_id, split="test-only", duration=v.duration, annotated_time=None,
                                 labelled=v.video_id in done) for v in vids])
    done = labels.all_labels()
    videos = [v for v in protocol.validation_videos() + protocol.fit_videos() if v.label == 1]
    return dict(dataset="mivia", total=len(videos), labelled=sum(v.video_id in done for v in videos),
                videos=[dict(video_id=v.video_id, split=v.split, duration=v.duration,
                             annotated_time=v.event_time, labelled=v.video_id in done) for v in videos])


@app.get("/api/labels/video/{video_id}")
def label_video_file(video_id: str, dataset: str = "mivia", token: str | None = None, user=Depends(current_user)):
    if _label_set(dataset) != "mivia":
        v = _ext_video(dataset, video_id)
        if not security.allowed(user or security.user_for_token(token), "reviewer"):
            raise HTTPException(401, "Sign in as a reviewer")
        web = external.web_path(v)
        if not web.is_file():
            raise HTTPException(409, "No browser copy yet: run wastewatch/evaluation/prepare_external.py")
        return FileResponse(web, media_type="video/webm")
    video = _dev_video(video_id)
    if not security.allowed(user or security.user_for_token(token), "reviewer"):
        raise HTTPException(401, "Sign in as a reviewer")
    if not video.path.is_file():
        raise HTTPException(404, "Video file missing")
    return FileResponse(video.path, media_type="video/mp4")


@app.get("/api/labels/{video_id}")
def get_label(video_id: str, dataset: str = "mivia", user=Depends(current_user)):
    if _label_set(dataset) != "mivia":
        v = _ext_video(dataset, video_id)
        if not security.allowed(user, "reviewer"):
            raise HTTPException(401, "Sign in as a reviewer")
        return dict(dataset=dataset, video_id=v.video_id, split="test-only", annotated_time=None,
                    duration=v.duration, label=labels.load_external(dataset, v.video_id))
    video = _dev_video(video_id)
    if not security.allowed(user, "reviewer"):
        raise HTTPException(401, "Sign in as a reviewer")
    return dict(dataset="mivia", video_id=video.video_id, split=video.split, annotated_time=video.event_time,
                duration=video.duration, label=labels.load(video.video_id))


class LabelObjectIn(BaseModel):
    release_time: float = Field(ge=0)
    visible: bool = True
    box: list[float] | None = None
    action_start: float | None = Field(default=None, ge=0)
    action_end: float | None = Field(default=None, ge=0)


class LabelIn(BaseModel):
    objects: list[LabelObjectIn] | None = Field(default=None, max_length=20)   # several items; else the fields below
    release_time: float | None = Field(default=None, ge=0)
    visible: bool = True
    box: list[float] | None = None
    frame_size: tuple[int, int]
    labeller: str = ""
    action_start: float | None = Field(default=None, ge=0)
    action_end: float | None = Field(default=None, ge=0)
    kind: str | None = None
    abandoned: bool = True      # outside sets only: false = nothing is left behind in this video


def _items(body: LabelIn) -> list[dict] | None:
    return None if body.objects is None else [o.model_dump() for o in body.objects]


@app.put("/api/labels/{video_id}")
def put_label(video_id: str, body: LabelIn, dataset: str = "mivia", user=Depends(current_user)):
    if _label_set(dataset) != "mivia":
        v = _ext_video(dataset, video_id)
        if not security.allowed(user, "reviewer"):
            raise HTTPException(401, "Sign in as a reviewer")
        try:
            saved = labels.save_external(dataset, v.video_id, body.abandoned, body.release_time, body.box,
                                         body.visible, body.frame_size, body.labeller or user["username"],
                                         body.action_start, body.action_end, items=_items(body))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        db.audit(user["id"], "label.save", f"{dataset}/{v.video_id}")
        return saved
    video = _dev_video(video_id)
    if not security.allowed(user, "reviewer"):
        raise HTTPException(401, "Sign in as a reviewer")
    if body.release_time is None and not body.objects:
        raise HTTPException(422, "release_time is required")
    try:
        saved = labels.save(video.video_id, body.release_time, body.box, body.visible, body.frame_size,
                            body.labeller or user["username"], body.action_start, body.action_end, body.kind,
                            items=_items(body))
    except (ValueError, protocol.ProtocolError) as exc:
        raise HTTPException(422, str(exc)) from exc
    db.audit(user["id"], "label.save", video.video_id)
    return saved


# ================================================================== website

LABEL_PAGE = config.V4_ROOT / "web" / "label"


@app.get("/label")
def label_page_redirect():
    return RedirectResponse("/label/")


if LABEL_PAGE.is_dir():
    app.mount("/label/", StaticFiles(directory=LABEL_PAGE, html=True), name="label")
if config.WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=config.WEB_DIST, html=True), name="web")
