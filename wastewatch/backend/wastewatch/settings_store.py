"""Validated system settings (stored in the database; safe defaults when unset).

Each setting has a type, limits and a default. Unknown keys and out-of-range values are refused,
so a bad request can never put the engine into an undefined state.
"""
from __future__ import annotations

import json

from wastewatch import db

MODES = ("fast", "balanced", "high")

SCHEMA = {
    # analysis
    "analysis.default_mode": dict(type="choice", choices=MODES, default="balanced"),
    "analysis.event_threshold": dict(type="float", min=0.2, max=0.95, default=0.5,
                                     help="Hybrid probability at or above which a window segment becomes an event candidate"),
    "analysis.uncertain_margin": dict(type="float", min=0.0, max=0.3, default=0.12,
                                      help="Events within this margin of the threshold are reported as uncertain"),
    "analysis.max_events": dict(type="int", min=1, max=20, default=6),
    "analysis.max_video_minutes": dict(type="int", min=1, max=180, default=30),
    # evidence
    "evidence.pre_seconds": dict(type="float", min=1, max=20, default=4.0),
    "evidence.post_seconds": dict(type="float", min=1, max=20, default=4.0),
    "evidence.clip_width": dict(type="int", min=320, max=1280, default=854),
    # privacy
    "privacy.mask_faces": dict(type="bool", default=True, help="Blur faces and head regions in every stored image and clip"),
    "privacy.keep_uploaded_videos": dict(type="bool", default=False,
                                         help="Keep the original upload after analysis (needed for full-video playback later)"),
    "privacy.retention_days": dict(type="int", min=1, max=3650, default=90,
                                   help="Incidents and evidence older than this are deleted automatically"),
    # live
    "live.alert_threshold": dict(type="float", min=0.2, max=0.95, default=0.6),
    "live.consecutive_windows": dict(type="int", min=1, max=6, default=2),
    "live.cooldown_seconds": dict(type="float", min=2, max=120, default=8.0),
    "live.allowed_stream_hosts": dict(type="text", default="",
                                      help="Comma-separated hosts allowed as RTSP/HTTP camera sources (empty: none)"),
    # waste
    "waste.min_confidence": dict(type="float", min=0.05, max=0.9, default=0.25,
                                 help="Below this, an item is reported as Unknown"),
}


def _coerce(key: str, value):
    spec = SCHEMA.get(key)
    if spec is None:
        raise ValueError(f"Unknown setting: {key}")
    kind = spec["type"]
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false")
        return value
    if kind in ("int", "float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number")
        value = int(value) if kind == "int" else float(value)
        if not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{key} must be between {spec['min']} and {spec['max']}")
        return value
    if kind == "choice":
        if value not in spec["choices"]:
            raise ValueError(f"{key} must be one of {spec['choices']}")
        return value
    if kind == "text":
        if not isinstance(value, str) or len(value) > 500:
            raise ValueError(f"{key} must be text (max 500 characters)")
        return value.strip()
    raise ValueError(key)


def all_settings() -> dict:
    stored = {r["key"]: json.loads(r["value"]) for r in db.query("SELECT key, value FROM settings")}
    return {k: stored.get(k, spec["default"]) for k, spec in SCHEMA.items()}


def get(key: str):
    row = db.one("SELECT value FROM settings WHERE key = ?", (key,))
    return json.loads(row["value"]) if row else SCHEMA[key]["default"]


def update(changes: dict) -> dict:
    clean = {k: _coerce(k, v) for k, v in changes.items()}   # validate everything before writing anything
    with db.tx() as con:
        for k, v in clean.items():
            con.execute("INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                        (k, json.dumps(v), db.now()))
    return all_settings()


def schema() -> dict:
    return {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in spec.items()} for k, spec in SCHEMA.items()}
