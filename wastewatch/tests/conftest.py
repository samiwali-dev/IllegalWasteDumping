import os
import sys
import tempfile
from pathlib import Path

# Isolated platform data for the whole test session (never the real database or evidence).
_HOME = tempfile.mkdtemp(prefix="ww-test-")
os.environ["WASTEWATCH_HOME"] = _HOME
os.environ["WASTEWATCH_PBKDF2_ROUNDS"] = "1000"
os.environ["WASTEWATCH_ADMIN_PASSWORD"] = "admin-password-for-tests"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import pytest  # noqa: E402


def pytest_collection_modifyitems(config, items):
    # A fresh clone has no datasets/ folder (the videos are not in git): skip, with the reason,
    # the tests that read MIVIA videos or splits instead of failing them.
    from wastewatch import config as ww
    if ww.MIVIA.is_dir():
        return
    skip = pytest.mark.skip(reason=f"needs the MIVIA-IWDD 500 dataset at {ww.MIVIA}")
    for item in items:
        if "mivia" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def app_client():
    from fastapi.testclient import TestClient
    from wastewatch import security
    from wastewatch.api.app import app
    with TestClient(app) as client:          # runs start-up: migrations, first admin, worker
        for name, role in (("rev", "reviewer"), ("view", "viewer")):
            try:
                security.create_user(name, f"{name}-password-123", role)
            except ValueError:
                pass
        yield client


def _token(client, user, password):
    r = client.post("/api/auth/login", json=dict(username=user, password=password))
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


@pytest.fixture(scope="session")
def admin(app_client):
    return _token(app_client, "admin", "admin-password-for-tests")


@pytest.fixture(scope="session")
def reviewer(app_client):
    return _token(app_client, "rev", "rev-password-123")


@pytest.fixture(scope="session")
def viewer(app_client):
    return _token(app_client, "view", "view-password-123")
