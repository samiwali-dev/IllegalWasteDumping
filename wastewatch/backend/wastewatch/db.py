"""SQLite storage with versioned migrations.

SQLite (WAL mode) fits a single-server deployment: no extra service, one file to back up.
The schema uses portable SQL types so it can move to PostgreSQL later if needed.
Every connection is short-lived; `tx()` commits or rolls back as a unit.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

from wastewatch import config

MIGRATIONS = [
    # 1: core platform schema
    """
    CREATE TABLE users (
        id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, display_name TEXT NOT NULL DEFAULT '',
        role TEXT NOT NULL CHECK (role IN ('admin', 'reviewer', 'viewer')),
        password_hash TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
    CREATE TABLE sessions (
        token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        created_at TEXT NOT NULL, expires_at TEXT NOT NULL);
    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
    CREATE TABLE sources (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('upload', 'sample', 'camera', 'stream')),
        zone TEXT NOT NULL DEFAULT '', url TEXT, created_at TEXT NOT NULL);
    CREATE TABLE analyses (
        id TEXT PRIMARY KEY, source_id INTEGER REFERENCES sources(id), video_name TEXT NOT NULL, video_path TEXT,
        mode TEXT NOT NULL, models TEXT NOT NULL, status TEXT NOT NULL
            CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
        stage TEXT NOT NULL DEFAULT '', progress REAL NOT NULL DEFAULT 0, error TEXT,
        attempts INTEGER NOT NULL DEFAULT 0, delete_video INTEGER NOT NULL DEFAULT 0,
        result TEXT, created_by INTEGER REFERENCES users(id),
        created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT);
    CREATE INDEX analyses_status ON analyses(status);
    CREATE TABLE incidents (
        id TEXT PRIMARY KEY, analysis_id TEXT REFERENCES analyses(id) ON DELETE SET NULL,
        source_id INTEGER REFERENCES sources(id), source_name TEXT NOT NULL DEFAULT '', zone TEXT NOT NULL DEFAULT '',
        origin TEXT NOT NULL CHECK (origin IN ('video', 'live')),
        detected_at TEXT NOT NULL, video_time REAL, start_time REAL, end_time REAL,
        interpretation TEXT NOT NULL, confidence REAL NOT NULL, action_score REAL,
        item_id TEXT, item_name_en TEXT, item_name_ar TEXT, bin TEXT, item_confidence REAL,
        box TEXT, frame_size TEXT, status TEXT NOT NULL DEFAULT 'pending'
            CHECK (status IN ('pending', 'verified', 'false_positive', 'uncertain', 'resolved')),
        duplicate_of TEXT REFERENCES incidents(id) ON DELETE SET NULL,
        engine_version TEXT NOT NULL, mode TEXT NOT NULL, evidence TEXT NOT NULL DEFAULT '{}',
        details TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
    CREATE INDEX incidents_status ON incidents(status);
    CREATE INDEX incidents_detected ON incidents(detected_at);
    CREATE TABLE reviews (
        id INTEGER PRIMARY KEY, incident_id TEXT NOT NULL REFERENCES incidents(id) ON DELETE CASCADE,
        user_id INTEGER REFERENCES users(id), from_status TEXT, to_status TEXT NOT NULL,
        corrected_item_id TEXT, corrected_interpretation TEXT, note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);
    CREATE TABLE audit_log (
        id INTEGER PRIMARY KEY, user_id INTEGER, action TEXT NOT NULL, target TEXT, detail TEXT, created_at TEXT NOT NULL);
    """,
]

_LOCK = threading.Lock()
_READY = False


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    config.HOME.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA busy_timeout = 30000")
    return con


def migrate() -> int:
    """Apply pending migrations; returns the schema version."""
    global _READY
    with _LOCK:
        con = connect()
        try:
            con.execute("PRAGMA journal_mode = WAL")
            version = con.execute("PRAGMA user_version").fetchone()[0]
            for i, sql in enumerate(MIGRATIONS[version:], start=version + 1):
                con.execute("BEGIN")
                try:
                    for statement in _statements(sql):
                        con.execute(statement)
                    con.execute(f"PRAGMA user_version = {i}")
                    con.execute("COMMIT")
                except Exception:
                    con.execute("ROLLBACK")
                    raise
            _READY = True
            return con.execute("PRAGMA user_version").fetchone()[0]
        finally:
            con.close()


def _statements(sql: str):
    return [s.strip() for s in sql.split(";") if s.strip()]


@contextmanager
def tx():
    if not _READY:
        migrate()
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        yield con
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def query(sql: str, params=()) -> list[dict]:
    if not _READY:
        migrate()
    con = connect()
    try:
        return [dict(r) for r in con.execute(sql, params).fetchall()]
    finally:
        con.close()


def one(sql: str, params=()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def audit(user_id, action: str, target: str | None = None, detail=None):
    with tx() as con:
        con.execute("INSERT INTO audit_log (user_id, action, target, detail, created_at) VALUES (?, ?, ?, ?, ?)",
                    (user_id, action, target, json.dumps(detail, ensure_ascii=False) if detail is not None else None, now()))


def reset_for_tests():
    global _READY
    _READY = False
