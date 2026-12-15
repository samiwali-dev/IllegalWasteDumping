"""All paths and shared constants in one place.

`WASTEWATCH_DATA` can point the server at another dataset folder (e.g. in Docker).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
V4_ROOT = PACKAGE_DIR.parents[1]                 # .../wastewatch
PROJECT_ROOT = V4_ROOT.parent                     # repository root (holds datasets/)

DATASETS = Path(os.environ.get("WASTEWATCH_DATA", PROJECT_ROOT / "datasets"))
MIVIA = DATASETS / "MIVIA-IWDD 500"
LABELS_V4 = Path(os.environ.get("WASTEWATCH_LABELS", DATASETS / "labels_v4"))   # user-made labels (fit/validation only)
TACO = DATASETS / "taco"
EXTERNAL = DATASETS / "external"                   # outside datasets used ONLY to test (e.g. ABODA); never trained on
LABELS_EXTERNAL = Path(os.environ.get("WASTEWATCH_LABELS_EXTERNAL", DATASETS / "labels_external"))
EXTERNAL_WEB = DATASETS / "v4_cache" / "external_web"   # browser-playable copies (originals are never changed)

WEIGHTS = PROJECT_ROOT / "weights"                # third-party files not in git: CLIP text encoder, optional YuNet
REPORTS = V4_ROOT / "reports"
WEB_DIST = V4_ROOT / "web" / "dist"

SEED = 42
VALIDATION_FRACTION = 0.2


@lru_cache(maxsize=1)
def device() -> str:
    """cuda > mps > cpu."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

# ------------------------------------------------------------------ platform (database, uploads, evidence)
HOME = Path(os.environ.get("WASTEWATCH_HOME", V4_ROOT / "data"))   # private: never served as static files
DB_PATH = HOME / "wastewatch.db"
UPLOADS = HOME / "uploads"
INCIDENTS = HOME / "incidents"           # one folder of evidence per incident
SECRET_FILE = HOME / "secret.key"
INITIAL_ADMIN_FILE = HOME / "initial_admin.txt"
# Requests from this computer itself (loopback, no proxy headers, localhost Host/Origin) act as the
# first admin without signing in. Network and tunnel requests still need a token. Set to 0 to turn off.
LOCAL_NO_LOGIN = os.environ.get("WASTEWATCH_LOCAL_NO_LOGIN", "1") == "1"
ENGINE_VERSION = "hybrid-1.0"
