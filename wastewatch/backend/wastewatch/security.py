"""Accounts, sessions, roles and signed media links.

* Passwords: PBKDF2-HMAC-SHA256 with a per-user salt (standard library, no extra dependency).
* Sessions: random bearer tokens; only their SHA-256 is stored, so a database leak does not leak sessions.
* Roles: viewer (read), reviewer (+ review incidents, run analyses), admin (+ users, settings, deletion).
* Media (evidence images/clips, uploaded videos) is never public. Pages get short-lived HMAC-signed
  links because <img>/<video> tags cannot send an Authorization header.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from datetime import datetime, timedelta, timezone

from wastewatch import config, db

ROLES = ("viewer", "reviewer", "admin")
SESSION_HOURS = 12
MEDIA_TTL_S = 6 * 3600
PBKDF2_ROUNDS = int(os.environ.get("WASTEWATCH_PBKDF2_ROUNDS", "240000"))


# ------------------------------------------------------------------ secrets

def secret_key() -> bytes:
    env = os.environ.get("WASTEWATCH_SECRET")
    if env:
        return env.encode()
    config.HOME.mkdir(parents=True, exist_ok=True)
    if not config.SECRET_FILE.is_file():
        config.SECRET_FILE.write_bytes(secrets.token_bytes(32))
    return config.SECRET_FILE.read_bytes()


# ------------------------------------------------------------------ passwords

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, rounds, salt, digest = stored.split("$")
        test = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(rounds))
        return hmac.compare_digest(test.hex(), digest)
    except (ValueError, TypeError):
        return False


def validate_password(password: str):
    if len(password) < 10:
        raise ValueError("Password must have at least 10 characters")


# ------------------------------------------------------------------ users

def create_user(username: str, password: str, role: str, display_name: str = "") -> dict:
    username = username.strip().lower()
    if not username or len(username) > 40 or not all(c.isalnum() or c in "._-" for c in username):
        raise ValueError("Username: 1-40 letters, digits, '.', '_' or '-'")
    if role not in ROLES:
        raise ValueError(f"Role must be one of {ROLES}")
    validate_password(password)
    with db.tx() as con:
        if con.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise ValueError("Username already exists")
        cur = con.execute("INSERT INTO users (username, display_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                          (username, display_name[:80], role, hash_password(password), db.now()))
    return public_user(db.one("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)))


def public_user(row: dict | None) -> dict | None:
    if row is None:
        return None
    return dict(id=row["id"], username=row["username"], display_name=row["display_name"], role=row["role"],
                active=bool(row["active"]), created_at=row["created_at"])


def ensure_initial_admin() -> str | None:
    """First start: create an 'admin' account. The password comes from WASTEWATCH_ADMIN_PASSWORD, or is
    generated and written to data/initial_admin.txt (a local file; it is never sent over the API)."""
    if db.one("SELECT 1 AS x FROM users LIMIT 1"):
        return None
    password = os.environ.get("WASTEWATCH_ADMIN_PASSWORD") or secrets.token_urlsafe(12)
    create_user("admin", password, "admin", "Administrator")
    if not os.environ.get("WASTEWATCH_ADMIN_PASSWORD"):
        config.INITIAL_ADMIN_FILE.write_text(
            "WasteWatch first administrator account. Change the password after signing in, then delete this file.\n"
            f"username: admin\npassword: {password}\n", encoding="utf-8")
    return "admin"


# ------------------------------------------------------------------ sessions

def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


_FAILS: dict[str, list[float]] = {}
_FAILS_LOCK = __import__("threading").Lock()
MAX_FAILS, FAIL_WINDOW_S = 5, 600.0
_DUMMY_HASH = None


class TooManyAttempts(PermissionError):
    pass


def _recent_fails(key: str, now: float) -> list[float]:
    return [t for t in _FAILS.get(key, []) if now - t < FAIL_WINDOW_S]


def login(username: str, password: str, client: str = "") -> tuple[str, dict]:
    """Sign in. After MAX_FAILS failures in FAIL_WINDOW_S for the same username or the same client address,
    further attempts are refused until the window passes. Unknown usernames cost the same hashing work, so
    timing does not reveal which accounts exist."""
    global _DUMMY_HASH
    name = username.strip().lower()
    keys = [f"u:{name}"] + ([f"c:{client}"] if client else [])
    now = time.time()
    with _FAILS_LOCK:
        if any(len(_recent_fails(k, now)) >= MAX_FAILS for k in keys):
            raise TooManyAttempts("Too many failed sign-in attempts. Try again in a few minutes.")
    row = db.one("SELECT * FROM users WHERE username = ?", (name,))
    if row is None:
        _DUMMY_HASH = _DUMMY_HASH or hash_password(secrets.token_hex(8))
        verify_password(password, _DUMMY_HASH)
    if not row or not row["active"] or not verify_password(password, row["password_hash"]):
        with _FAILS_LOCK:
            for k in keys:
                _FAILS[k] = _recent_fails(k, now) + [now]
        time.sleep(0.3)  # slows down guessing
        raise PermissionError("Wrong username or password")
    with _FAILS_LOCK:
        _FAILS.pop(f"u:{name}", None)
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS)
    with db.tx() as con:
        con.execute("DELETE FROM sessions WHERE expires_at < ?", (db.now(),))
        con.execute("INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                    (_token_hash(token), row["id"], db.now(), expires.isoformat(timespec="seconds")))
    return token, public_user(row)


def user_for_token(token: str | None) -> dict | None:
    if not token:
        return None
    row = db.one("SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
                 "WHERE s.token_hash = ? AND s.expires_at > ? AND u.active = 1", (_token_hash(token), db.now()))
    return public_user(row)


def logout(token: str):
    with db.tx() as con:
        con.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


def allowed(user: dict | None, role: str) -> bool:
    return user is not None and ROLES.index(user["role"]) >= ROLES.index(role)


# ------------------------------------------------------------------ signed media links

def sign(path: str, ttl: int = MEDIA_TTL_S) -> str:
    """`/api/media/...` path -> path?exp=..&sig=.. valid for `ttl` seconds."""
    exp = int(time.time()) + ttl
    sig = hmac.new(secret_key(), f"{path}|{exp}".encode(), hashlib.sha256).hexdigest()[:32]
    return f"{path}?exp={exp}&sig={sig}"


def check_signature(path: str, exp: int, sig: str) -> bool:
    if exp < time.time():
        return False
    good = hmac.new(secret_key(), f"{path}|{exp}".encode(), hashlib.sha256).hexdigest()[:32]
    return hmac.compare_digest(good, sig or "")
