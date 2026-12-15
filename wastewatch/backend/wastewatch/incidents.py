"""Incident records: creation, duplicate detection, review workflow, retention."""
from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime, timedelta, timezone

from wastewatch import config, db, security
from algorithms.common.geometry import iou

STATUSES = ("pending", "verified", "false_positive", "uncertain", "resolved")
INTERPRETATIONS = ("left_behind", "object_retrieved", "pre_existing", "no_actor_nearby", "no_object_located", "unclear")
JSON_FIELDS = ("box", "frame_size", "evidence", "details")


def new_id() -> str:
    return "INC-" + datetime.now(timezone.utc).strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()


def _decode(row: dict | None, sign_media: bool = True) -> dict | None:
    if row is None:
        return None
    for k in JSON_FIELDS:
        if row.get(k) is not None:
            row[k] = json.loads(row[k])
    if sign_media:
        files = (row.get("evidence") or {}).get("files", {})
        row["media"] = {k: security.sign(f"/api/media/incidents/{row['id']}/{name}") for k, name in files.items()}
    return row


def find_duplicate(con, source_id, origin: str, video_time, box, analysis_id=None) -> str | None:
    """Same source, close in time (video: 3 s within one analysis; live: 30 s wall clock), overlapping box."""
    if origin == "video":
        rows = con.execute("SELECT id, video_time, box FROM incidents WHERE analysis_id = ? AND duplicate_of IS NULL",
                           (analysis_id,)).fetchall()
        close = [r for r in rows if r["video_time"] is not None and video_time is not None and abs(r["video_time"] - video_time) <= 3.0]
    else:
        since = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat(timespec="seconds")
        close = con.execute("SELECT id, video_time, box FROM incidents WHERE source_id IS ? AND origin = 'live' "
                            "AND detected_at >= ? AND duplicate_of IS NULL", (source_id, since)).fetchall()
    for r in close:
        other = json.loads(r["box"]) if r["box"] else None
        if box is None or other is None or iou(box, other) >= 0.4:
            return r["id"]
    return None


def create(*, incident_id: str, analysis_id: str | None, source: dict | None, origin: str, video_time, start_time, end_time,
           interpretation: str, confidence: float, action_score, item: dict | None, box, frame_size, status: str,
           mode: str, evidence: dict, details: dict) -> dict:
    if interpretation not in INTERPRETATIONS or status not in STATUSES:
        raise ValueError("Bad incident interpretation or status")
    now = db.now()
    item = item or {}
    with db.tx() as con:
        if analysis_id and not con.execute("SELECT 1 FROM analyses WHERE id = ?", (analysis_id,)).fetchone():
            analysis_id = None   # direct engine use without a stored analysis
        dup = find_duplicate(con, (source or {}).get("id"), origin, video_time, box, analysis_id)
        con.execute(
            "INSERT INTO incidents (id, analysis_id, source_id, source_name, zone, origin, detected_at, video_time, start_time, "
            "end_time, interpretation, confidence, action_score, item_id, item_name_en, item_name_ar, bin, item_confidence, box, "
            "frame_size, status, duplicate_of, engine_version, mode, evidence, details, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (incident_id, analysis_id, (source or {}).get("id"), (source or {}).get("name", ""), (source or {}).get("zone", ""),
             origin, now, video_time, start_time, end_time, interpretation, round(float(confidence), 4),
             None if action_score is None else round(float(action_score), 4), item.get("item_id"), item.get("name_en"),
             item.get("name_ar"), item.get("bin"), item.get("confidence"), json.dumps(box) if box else None,
             json.dumps(frame_size) if frame_size else None, status, dup, config.ENGINE_VERSION, mode,
             json.dumps(evidence), json.dumps(details, ensure_ascii=False), now, now))
    return get(incident_id)


def get(incident_id: str) -> dict | None:
    return _decode(db.one("SELECT * FROM incidents WHERE id = ?", (incident_id,)))


SORTS = {"newest": "detected_at DESC", "oldest": "detected_at ASC", "confidence": "confidence DESC", "status": "status ASC, detected_at DESC"}


def search(status=None, item_id=None, source=None, origin=None, q=None, date_from=None, date_to=None,
           min_confidence=None, include_duplicates=True, sort="newest", page=1, per_page=20) -> dict:
    where, params = [], []
    for col, val in (("status", status), ("item_id", item_id), ("origin", origin)):
        if val:
            where.append(f"{col} = ?"); params.append(val)
    if source:
        where.append("source_name = ?"); params.append(source)
    if q:
        where.append("(id LIKE ? OR source_name LIKE ? OR item_name_en LIKE ? OR item_name_ar LIKE ?)")
        params += [f"%{q}%"] * 4
    if date_from:
        where.append("detected_at >= ?"); params.append(date_from)
    if date_to:
        where.append("detected_at <= ?"); params.append(date_to + "T23:59:59" if len(date_to) == 10 else date_to)
    if min_confidence is not None:
        where.append("confidence >= ?"); params.append(float(min_confidence))
    if not include_duplicates:
        where.append("duplicate_of IS NULL")
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    per_page = max(1, min(100, int(per_page)))
    page = max(1, int(page))
    total = db.one(f"SELECT COUNT(*) AS n FROM incidents {clause}", params)["n"]
    rows = db.query(f"SELECT * FROM incidents {clause} ORDER BY {SORTS.get(sort, SORTS['newest'])} LIMIT ? OFFSET ?",
                    params + [per_page, (page - 1) * per_page])
    return dict(total=total, page=page, per_page=per_page, items=[_decode(r) for r in rows])


def review(incident_id: str, user: dict, status: str, note: str = "", corrected_item_id: str | None = None,
           corrected_interpretation: str | None = None) -> dict:
    if status not in STATUSES:
        raise ValueError(f"Status must be one of {STATUSES}")
    if corrected_interpretation and corrected_interpretation not in INTERPRETATIONS:
        raise ValueError("Unknown interpretation")
    item = None
    if corrected_item_id:
        from wastewatch.waste.catalog import BY_ID, describe
        if corrected_item_id not in BY_ID:
            raise ValueError("Unknown waste item")
        item = describe(corrected_item_id)
    with db.tx() as con:
        row = con.execute("SELECT status FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        if row is None:
            raise KeyError(incident_id)
        sets, params = ["status = ?", "updated_at = ?"], [status, db.now()]
        if item:
            sets += ["item_id = ?", "item_name_en = ?", "item_name_ar = ?", "bin = ?"]
            params += [item["item_id"], item["name_en"], item["name_ar"], item["bin"]]
        if corrected_interpretation:
            sets.append("interpretation = ?"); params.append(corrected_interpretation)
        con.execute(f"UPDATE incidents SET {', '.join(sets)} WHERE id = ?", params + [incident_id])
        con.execute("INSERT INTO reviews (incident_id, user_id, from_status, to_status, corrected_item_id, corrected_interpretation, "
                    "note, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (incident_id, user["id"], row["status"], status, corrected_item_id, corrected_interpretation, note[:1000], db.now()))
    db.audit(user["id"], "incident.review", incident_id, dict(status=status, item=corrected_item_id))
    return get(incident_id)


def history(incident_id: str) -> list[dict]:
    return db.query("SELECT r.*, u.username FROM reviews r LEFT JOIN users u ON u.id = r.user_id "
                    "WHERE incident_id = ? ORDER BY r.id", (incident_id,))


ID_PATTERN = re.compile(r"^INC-\d{8}-[0-9A-F]{6}$")


def delete(incident_id: str, user: dict | None = None) -> bool:
    if not ID_PATTERN.match(incident_id or ""):
        return False
    with db.tx() as con:
        n = con.execute("DELETE FROM incidents WHERE id = ?", (incident_id,)).rowcount
    folder = (config.INCIDENTS / incident_id).resolve()
    if n and folder.parent == config.INCIDENTS.resolve():   # never outside the incidents folder
        shutil.rmtree(folder, ignore_errors=True)
    if n and user:
        db.audit(user["id"], "incident.delete", incident_id)
    return bool(n)


def purge_older_than(days: int) -> int:
    """Retention: delete incidents (and their evidence) detected more than `days` ago."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    ids = [r["id"] for r in db.query("SELECT id FROM incidents WHERE detected_at < ?", (cutoff,))]
    for i in ids:
        delete(i)
    if ids:
        db.audit(None, "retention.purge", None, dict(count=len(ids), days=days))
    return len(ids)


def verified_feedback() -> list[dict]:
    """Reviewed incidents usable for dataset improvement (only human-verified decisions; never auto-retraining)."""
    return db.query("SELECT i.id, i.analysis_id, i.video_time, i.box, i.item_id, i.interpretation, i.status, r.note "
                    "FROM incidents i JOIN reviews r ON r.incident_id = i.id "
                    "WHERE i.status IN ('verified', 'false_positive') ORDER BY i.id")
